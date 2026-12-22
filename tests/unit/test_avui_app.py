"""Exercise the optional Wairu bridge through a mounted AVUI composer and backend."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("avui")

from avui.backend import HeadlessBackend, HeadlessConfig
from avui.core import Size

from tests.fixtures.interaction import wait_for as wait_for
from wairu.repl.session import REPLSession
from wairu.tui.avui_app import WairuAvui


class ReviewSession:
    def get_transcript(self):
        return [{"role": "user", "content": "Earlier message"}]

    def _wairu_config_section(self, _name):
        return {}

    def attach_ui(self, ui):
        self.ui = ui

    async def _chat(self, prompt):
        self.ui.token("Checking.")
        decision = await self.ui.approve(SimpleNamespace(name="patch_file"), {"path": prompt})
        self.ui.assistant_message("Approved." if decision else "Denied.")


async def test_dictation_keeps_the_previous_draft_and_never_submits_it():
    requests = asyncio.Queue()
    chat = []

    class Session(ReviewSession):
        prepare_dictation = REPLSession.prepare_dictation

        async def transcribe_draft_audio(self, source):
            reply = asyncio.get_running_loop().create_future()
            requests.put_nowait((source, reply))
            return await reply

        async def _chat(self, prompt):
            chat.append(prompt)

    backend = HeadlessBackend(HeadlessConfig(Size(100, 30)))
    host = WairuAvui(Session(), backend)
    run = asyncio.create_task(host.run())

    async def submit(text):
        host.composer.set_text(text)
        assert host.composer.submit()
        return await asyncio.wait_for(requests.get(), 4)

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        path, reply = await submit('/dictate "spoken note.wav"\nExisting draft')
        assert path == Path("spoken note.wav")
        reply.set_result("\x1b[32mReview the build.\x1b[0m")
        await wait_for(lambda: not host.composer.submission_pending)
        await wait_for(lambda: "Transcript added to draft" in backend.plain_text())
        assert "Transcribing recording" not in backend.plain_text()
        assert host.composer.value == "Existing draft\n\nReview the build."
        assert chat == []

        for content in ("/quit", "! echo spoken", "@reviewer Look at the build"):
            _, reply = await submit('/dictate "spoken note.wav"')
            reply.set_result(f"\x1b[32m{content}\x1b[0m")
            await wait_for(lambda: not host.composer.submission_pending)
            assert host.composer.value == f"Transcript\n\n{content}"
            assert chat == []

        command = '/dictate "spoken note.wav"\nDo not lose this'
        _, reply = await submit(command)
        assert host.composer.cancel_or_clear()
        await wait_for(reply.cancelled)
        await wait_for(lambda: "Transcribing recording" not in backend.plain_text())
        assert host.composer.value == command and chat == []
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_theme_preview_escape_and_save_keep_the_pending_approval(tmp_path):
    from avui.backend.capabilities import CapabilityProfile, ColorCapabilities, ColorLevel
    from avui.core import Point
    from avui.render import Color
    from avui.runtime import EventEmitter, VirtualClock

    from wairu.repl.appearance import profile_theme

    profile = tmp_path / "ui.toml"
    original = '# owner profile\n[wairu.interactive]\ntheme = "dark" # palette\nrecord_turns = true\n'
    profile.write_text(original)
    profile.chmod(0o640)
    session = ReviewSession()
    session.config_path = profile
    backend = HeadlessBackend(HeadlessConfig(Size(80, 24)), profile=CapabilityProfile(
        color=ColorCapabilities(level=ColorLevel.TRUECOLOR),
    ))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "theme-test")

    def press(key, *, text=False):
        backend.push_event(emitter.emit("input.text" if text else "input.key.pressed",
                                        {"text": key} if text else {"key": key}))

    async def send(text):
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text(text)
        assert host.composer.submit()

    def background():
        return backend.committed_canvas.cell(Point(79, 0)).style.bg

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        assert host.theme.current == "dark" and background() == Color.rgb(20, 28, 36)
        await send("source.py")
        await wait_for(lambda: host.pending is not None and not host.pending.done())
        decision, pending = host.decision_id, host.pending
        await send("/theme")
        await wait_for(lambda: host.theme_picker is not None and "Terminal theme" in backend.plain_text())
        press("Down")
        await wait_for(lambda: background() == Color.rgb(243, 246, 249))
        assert host.theme.current == "dark" and profile.read_text() == original
        press("Esc")
        await wait_for(lambda: host.theme_picker is None and background() == Color.rgb(20, 28, 36))
        assert host.pending is pending and host.decision_id == decision

        await send("/theme")
        await wait_for(lambda: host.theme_picker is not None)
        press("End")
        await wait_for(lambda: background() == Color.rgb(0, 0, 0))
        press("s", text=True)
        await wait_for(lambda: host.theme_picker is None and host.theme.current == "high-contrast", timeout=20)
        assert profile_theme(profile) == "high-contrast" and profile.stat().st_mode & 0o777 == 0o640
        assert profile.read_text() == original.replace('"dark"', '"high-contrast"')
        assert WairuAvui(session, HeadlessBackend()).theme.current == "high-contrast"
        assert host.pending is pending and not pending.done()
        await send(f"/deny {decision}")
        await wait_for(lambda: "Denied." in backend.plain_text())
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_reopened_avui_recalls_only_user_prompts_and_restores_the_unsent_draft():
    class Session(ReviewSession):
        def get_transcript(self):
            return [
                {"role": "user", "content": "Earlier message\nSecond line"},
                {"role": "assistant", "content": "Provider reply"},
                {"role": "user", "content": "/provider add fixture"},
                {"role": "user", "content": "New request"},
                {"role": "user", "content": "Background answer", "kind": "background_answer"},
                {"role": "user", "content": "Change direction", "kind": "steering"},
            ]

        async def _chat(self, prompt):
            pytest.fail("History recall must leave the text unsent")

    backend = HeadlessBackend()
    host = WairuAvui(Session(), backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text("An unsent draft")
        for expected in ("New request", "Earlier message\nSecond line"):
            assert host.composer.history_previous()
            assert host.composer.value == expected
        for expected in ("New request", "An unsent draft"):
            assert host.composer.history_next()
            assert host.composer.value == expected
        assert not host.composer.history_next()
    finally:
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("source", ["file", "menu", "slash"])
async def test_shell_recovery_records_the_observation_reviewed_in_avui(tmp_path, monkeypatch, source):
    from wairu.repl.recovery import TurnRecovery
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.shell_recovery import local_shell_proof

    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr("wairu.repl.recovery.default_journal", lambda: journal)
    turn = CodingReceipts(journal, str(tmp_path), parent="owner")
    await turn.open_interactive(llmcore_session_id="owner", display_prompt="Run the workspace verifier")
    call = {"id": "verify", "name": "run_command", "arguments": {"command": "python check_fixture.py"}}
    await turn.add("attempt.settled", "0", step=0, calls=[call])

    async def approve():
        return True

    assert await turn.interactive_approval(call, 0, None, approve)
    await turn.add_call("effect.started", 0, call["id"], call_id=call["id"], proof=local_shell_proof(call))
    key = turn.call_key(0, call["id"])
    observed = tmp_path / "observed.json"
    if source == "file":
        observed.write_text(json.dumps({"returncode": 7, "stdout": "", "stderr": "Observed verifier failure."}))
    session = ReviewSession()
    session.session_id = "owner"
    session.turn_recovery = TurnRecovery(session)
    if source == "slash":
        command = f'{turn.id} {turn.effect_sequences[key]} {turn.tail} --unknown "No exit receipt survived"'
        message = await session.turn_recovery.command("resolve-shell", command)
        assert "Recorded unknown shell outcome" in message
        turn.load()
        shell = turn.results[key]["result"]
        assert shell["error_code"] == "outcome_unknown" and shell["error"].endswith("No exit receipt survived")
        return
    backend = HeadlessBackend(HeadlessConfig(Size(104, 26)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: host.composer.mounted)
        host.composer.set_text("/recovery route")
        assert host.composer.submit()
        await wait_for(lambda: "This turn has no restorable first prompt" in backend.plain_text())
        assert host.recovery_view is None
        turn.load()
        assert turn.archive_request is None
        host.composer.set_text("/recovery pick")
        assert host.composer.submit()
        await wait_for(lambda: host.recovery_view is not None and "Supply result" in backend.plain_text())
        view = host.recovery_view
        if source == "menu":
            assert "Record unknown shell outcome" in backend.plain_text()
            view.selection.move_cursor(1)
            assert view.selection.activate_cursor()
            await wait_for(lambda: "Recorded unknown shell outcome" in backend.plain_text(), timeout=20)
            turn.load()
            saved = turn.results[key]["result"]
            assert saved["error_code"] == "outcome_unknown" and saved["result"] is None
            return
        assert view.selection.activate_cursor()
        view.input_field.set_value(observed.name)
        assert view.input_field.submit()
        await wait_for(lambda: "Observed verifier failure." in backend.plain_text())
        assert "python check_fixture.py" in backend.plain_text() and not turn.results
        observed.write_text(json.dumps({"returncode": 0, "stdout": "Changed after preview", "stderr": ""}))
        view.selection.move_cursor(1)
        assert view.selection.activate_cursor()
        await wait_for(lambda: "Recorded operator-observed shell outcome" in backend.plain_text(), timeout=20)
        turn.load()
        saved = turn.results[key]["result"]
        assert saved["result"]["returncode"] == 7 and saved["result"]["stderr"] == "Observed verifier failure."
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_artifacts_command_reopens_verified_workspace_output(tmp_path, monkeypatch):
    from avui.runtime import EventEmitter, VirtualClock

    from wairu.repl.artifact_commands import artifact_command_report, parse_artifact_command
    from wairu.sessions.journal import default_journal
    from wairu.sessions.produced_artifacts import ProducedArtifact, publish_artifact_batch

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.tool_artifacts.ensure_output_reaper", lambda _root: None)
    journal = default_journal()
    workspace = str(tmp_path.resolve())
    monkeypatch.setattr("wairu.sessions.produced_artifacts.PRODUCED_CATALOG_PAGE_SIZE", 1)
    opening = b"Verified evidence in the saved report."
    evidence = opening + b"\n" + b"x" * 5_000 + b"\nSecond evidence from the saved report."
    report, (artifact,) = publish_artifact_batch(
        journal, workspace, "research", kind="research",
        outputs=(ProducedArtifact("Workspace report", "text/plain", evidence),),
    )
    publish_artifact_batch(
        journal, workspace, "generate", kind="media",
        outputs=(ProducedArtifact("Generated speech", "audio/mpeg", b"ID3"),),
    )
    publish_artifact_batch(
        journal, str(tmp_path / "elsewhere"), "foreign", kind="media",
        outputs=(ProducedArtifact("Foreign catalog", "audio/mpeg", b"ID3"),),
    )
    direct = await artifact_command_report(*parse_artifact_command(f"research {report} {artifact['artifact_id']}"))
    assert "Verified evidence in the saved report." in direct

    backend = HeadlessBackend(HeadlessConfig(Size(90, 24)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "artifact-library-test")

    def press(key):
        backend.push_event(emitter.emit("input.key.pressed", {"key": key, "repeat": False}))

    try:
        await wait_for(lambda: host.composer.tree is not None)
        host.composer.set_text("/artifacts")
        assert host.composer.submit()
        await wait_for(lambda: "Generated speech" in backend.plain_text())
        assert "Foreign catalog" not in backend.plain_text()
        assert "Workspace report" not in backend.plain_text()
        library = host.artifact_library
        library.activate("older")
        await wait_for(lambda: "Workspace report" in backend.plain_text())
        press("Enter")
        # AVUI posts mount hooks separately from attaching the view.
        await wait_for(lambda: host.artifact_browser is not None and host.artifact_browser.key_handler is not None)
        press("Enter")
        await wait_for(lambda: "Verified evidence in the saved report." in backend.plain_text())
        browser = host.artifact_browser
        press("Ctrl+F")
        await wait_for(lambda: host.surface.tree.focused_widget is browser.query)
        browser.query.set_value("draft")
        press("Esc")
        await wait_for(lambda: host.surface.tree.focused_widget is browser.selection)
        assert host.artifact_browser is browser and "Verified evidence" in backend.plain_text()
        press("Ctrl+F")
        await wait_for(lambda: host.surface.tree.focused_widget is browser.query)
        browser.query.set_value("evidence")
        press("Enter")
        await wait_for(lambda: "match bytes [9, 17)" in backend.plain_text())
        press("Enter")
        second = evidence.rindex(b"evidence")
        await wait_for(lambda: f"match bytes [{second}, {second + 8})" in backend.plain_text())
        assert "Second evidence from the saved report." in backend.plain_text()
        press("Enter")
        await wait_for(lambda: "No matching text in retained bytes" in backend.plain_text())
        press("Enter")
        await wait_for(lambda: f"match bytes [{second}, {second + 8})" in backend.plain_text())
        press("Esc")
        await wait_for(lambda: host.artifact_browser is None and host.surface.tree.focused_widget is library.selection)
        press("Esc")
        await wait_for(lambda: host.artifact_library is None and host.surface.tree.focused_widget is host.composer)
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_copy_reads_completed_history_during_an_active_stream(monkeypatch):
    from unittest.mock import AsyncMock

    copy = AsyncMock(return_value="desktop")
    monkeypatch.setattr("wairu.tui.clipboard.copy_text", copy)
    release = asyncio.Event()

    class Parent(ReviewSession):
        def get_transcript(self):
            return [{"role": "assistant", "content": "The previous answer."}]

        async def _chat(self, prompt):
            self.ui.token("Unfinished response.")
            await release.wait()
            self.ui.assistant_message("Unfinished response. Now complete.")

    backend = HeadlessBackend(HeadlessConfig(Size(84, 24)))
    host = WairuAvui(Parent(), backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "The previous answer." in backend.plain_text())
        host.composer.set_text("A follow-up")
        assert host.composer.submit()
        await wait_for(lambda: host.streaming_block is not None)
        foreground = host.turn
        host.composer.set_text("/copy")
        assert host.composer.submit()
        await wait_for(lambda: "Copied reply to clipboard" in host.notices.history_text())
        copy.assert_awaited_once_with("The previous answer.", suspend=host.app.suspend_for)
        assert host.turn is foreground and not foreground.done()
        assert host.streaming_block is not None
    finally:
        release.set()
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("when", ["sealing", "streaming", "force-exit"])
async def test_quit_can_drain_the_current_turn_without_admitting_another(when):
    from types import SimpleNamespace

    release = asyncio.Event()
    receipt = SimpleNamespace(closed=None, archived=None, sealing_reply=when == "sealing", exit_after_reply=False)

    class Parent(ReviewSession):
        async def _chat(self, prompt):
            self.ui.recorded_turn_preparing(receipt)
            await self.ui.recorded_turn_started(receipt)
            self.ui.token("The model answer.")
            await release.wait()
            receipt.closed = {"response": "The model answer."}
            self.ui.assistant_message(receipt.closed["response"])
            return True

    backend = HeadlessBackend(HeadlessConfig(Size(84, 24)))
    host = WairuAvui(Parent(), backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: host.surface.tree is not None)
        host.composer.set_text("A question")
        assert host.composer.submit()
        await wait_for(lambda: host.streaming_block is not None)
        host.composer.set_text("/quit" if when == "sealing" else "/quit --after-turn")
        assert host.composer.submit()
        await wait_for(lambda: host._quit_wait is not None)
        assert receipt.exit_after_reply is (when == "sealing")
        assert not host.turn.done() and not run.done() and not host._idle_for_prompt()
        if when == "force-exit":
            await wait_for(lambda: not host.composer.submission_pending)
            host.composer.set_text("/quit")
            assert host.composer.submit()
        else:
            release.set()
        await asyncio.wait_for(run, 5)
        assert (receipt.closed is None) is (when == "force-exit")
    finally:
        if not run.done():
            release.set()
            host.app.stop(reason="test complete")
            await run


async def test_ctrl_c_copies_selected_draft_then_stops_the_turn_and_confirms_quit(monkeypatch):
    from avui.runtime import EventEmitter, VirtualClock

    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    clock = VirtualClock()
    emitter = EventEmitter(lambda: 1, clock, "interrupt-test")
    monkeypatch.setattr("wairu.tui.interrupt.monotonic", lambda: clock.now_ms / 1000)

    def press(key):
        backend.push_event(emitter.emit("input.key.pressed", {"key": key, "repeat": False}))

    try:
        await wait_for(lambda: host.composer.tree is not None)
        tree = host.composer.tree
        confirmation = tree.find("terminal-quit-confirmation")
        host.submit("Review this", lambda *_: None)
        await wait_for(lambda: host.pending is not None)
        host.composer.set_text("Unsent follow-up")
        host.composer.select_all()
        assert host.composer.has_selection

        press("Ctrl+C")
        await wait_for(lambda: not host.composer.has_selection)
        assert not host.turn.done()
        press("Ctrl+C")
        await wait_for(host.turn.done)
        assert "Quit Wairu?" not in backend.plain_text()
        assert host.composer.value == "Unsent follow-up"

        press("Ctrl+C")
        await wait_for(lambda: confirmation.is_open)
        assert not run.done()
        press("Esc")
        await wait_for(lambda: tree.focused_widget is host.composer)
        assert host.composer.value == "Unsent follow-up"

        press("Ctrl+C")
        await wait_for(lambda: "Nothing to interrupt" in backend.plain_text())
        assert not confirmation.is_open
        press("Ctrl+\\")
        await wait_for(lambda: confirmation.is_open)
        stay = tree.focused_widget
        press("Tab")
        await wait_for(lambda: tree.focused_widget is not stay)
        press("Enter")
        await asyncio.wait_for(asyncio.shield(run), 4)
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_composer_can_submit_review_and_decide_exact_pending_request(monkeypatch):
    from avui.runtime import EventEmitter, VirtualClock

    from wairu.repl import swarm_launch

    async def fail_swarm_inspection(*args):
        raise RuntimeError("private fixture provider detail")

    monkeypatch.setattr(swarm_launch, "operator_swarm_command", fail_swarm_inspection)
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    session = ReviewSession()
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "approval-test")

    def press(key):
        backend.push_event(emitter.emit("input.key.pressed", {"key": key, "repeat": False}))

    async def submit(text):
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text(text)
        assert host.composer.submit()

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        await submit("parser.py")
        await wait_for(lambda: "/allow 1" in backend.plain_text())
        assert host.streaming_block is None
        await submit("/swarm status")
        await wait_for(lambda: "Local swarm unavailable." in backend.plain_text())
        assert not host.pending.done()
        pending = host.pending
        await submit("/swarm list")
        await wait_for(lambda: "/swarm list stopped unexpectedly (RuntimeError)" in backend.plain_text())
        assert "private fixture provider detail" not in backend.plain_text()
        assert host.pending is pending and not pending.done()
        await submit("/allow 99")
        await wait_for(lambda: not host.composer.submission_pending)
        assert not host.pending.done()
        await submit("/new")
        await wait_for(lambda: "Command kept" in backend.plain_text())
        assert host.composer.value == "/new"
        assert not host.pending.done()
        pending, caret = host.pending, host.composer.cursor
        press("Alt+R")
        await wait_for(lambda: "Review approval 1" in backend.plain_text())
        press("Esc")
        await wait_for(lambda: host.approval_view is None)
        assert host.pending is pending and not pending.done()
        assert host.composer.value == "/new" and host.composer.cursor == caret
        press("Alt+R")
        await wait_for(lambda: host.approval_view is not None and host.approval_view._handler is not None)
        press("Alt+D")
        await wait_for(lambda: "Denied." in backend.plain_text())
        assert host.approval_view is None and host.composer.value == "/new"
        await submit("second.py")
        await wait_for(lambda: "/allow 2" in backend.plain_text())
        await submit("/allow 2")
        await wait_for(lambda: "Approved." in backend.plain_text())
        await submit("/quit")
    finally:
        host.app.stop(reason="test complete")
        await run
    assert session.ui is None
    assert list(b.content for b in host.model.blocks).count("Checking.") == 2


async def test_file_approval_reviews_diff_and_exact_arguments_in_a_narrow_terminal(tmp_path, monkeypatch):
    from avui.runtime import EventEmitter, VirtualClock

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "quotes" / "price.py"
    diff = (f"--- a/{str(path).lstrip('/')}\n+++ b/{str(path).lstrip('/')}\n"
            "@@ -1 +1 @@\n-old_price = 5\n+new_price = 6\n"
            "@@ -12 +12 @@\n-old_limit = 8\n+new_limit = 9\n")

    class PatchReview(ReviewSession):
        async def _chat(self, prompt):
            context = SimpleNamespace(preview=SimpleNamespace(diff=diff), recorded_number=1)
            allowed = await self.ui.approve(SimpleNamespace(name="patch_file"), {"path": str(path)}, context)
            self.ui.assistant_message("Approved patch." if allowed else "Denied patch.")

    backend = HeadlessBackend(HeadlessConfig(Size(60, 18)))
    host = WairuAvui(PatchReview(), backend)
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "approval-diff-test")

    def press(key):
        backend.push_event(emitter.emit("input.key.pressed", {"key": key, "repeat": False}))

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text("Upgrade fixture prices.")
        assert host.composer.submit()
        await wait_for(lambda: host.pending is not None)
        pending = host.pending
        press("Alt+R")
        await wait_for(lambda: "Tab details" in backend.plain_text())
        view = host.approval_view
        assert view.diff_view.model.hunks[0].new_path == "quotes/price.py"
        assert "new_price = 6" in backend.plain_text()
        press("Right")
        await wait_for(lambda: view.diff_view.current_hunk_index == 1)
        press("Tab")
        await wait_for(lambda: "Tab diff" in backend.plain_text())
        assert host.surface.tree.focused_widget is view.details
        assert '"path":' in backend.plain_text()
        assert host.pending is pending and not pending.done()
        press("Tab")
        await wait_for(lambda: "Tab details" in backend.plain_text())
        assert view.diff_view.current_hunk_index == 1
        press("Alt+A")
        await wait_for(lambda: "Approved patch." in backend.plain_text())
        assert host.approval_view is None
    finally:
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("diff", [
    "--- a/quote.py\n+++ b/quote.py\n@@ -1,2 +1,2 @@\n-old\n+new\n",
    "Create empty file prices.json\n\n--- a/quote.py\n+++ b/quote.py\n@@ -1 +1 @@\n-old\n+new\n",
])
def test_approval_keeps_raw_details_when_the_diff_view_would_omit_changes(diff):
    from wairu.tui.approval_view import ApprovalView

    view = ApprovalView("Review approval 1", diff, lambda _: None, diff=diff)
    assert view.diff_view is None and view.review_focus is view.details


async def test_owner_steering_recovers_lost_acknowledgement_without_retargeting(tmp_path, monkeypatch):
    from avui.runtime import Event

    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.turn_steering import bind_steering, queue_steering, queued_steering

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turns, written = [], []

    class Session(ReviewSession):
        async def _chat(self, prompt):
            turn = CodingReceipts(journal, workspace, parent="owner")
            await turn.open_interactive(llmcore_session_id="owner", display_prompt=prompt, owner_steering=True)
            turns.append(turn)
            await self.ui.recorded_turn_started(turn)
            await self.ui.approve(SimpleNamespace(name="patch_file"), {"path": prompt})
            selection = queued_steering(turn)
            await turn.add(
                "attempt.started", "0", step=0, steering=selection,
                before_insert=lambda db: bind_steering(db, turn, 0, selection),
            )
            await turn.add("attempt.settled", "0", step=0, calls=[], text="Done", history="proof")
            await turn.add("turn.closed", "", response="Done")

    def lose_ack(*args):
        written.append(queue_steering(*args))
        raise OSError("Reply lost after commit")

    monkeypatch.setattr("wairu.tui.avui_app.queue_steering", lose_ack)
    host = WairuAvui(Session(), HeadlessBackend(HeadlessConfig(Size(80, 24))))
    run = asyncio.create_task(host.run())

    async def submit(text):
        host.composer.set_text(text)
        assert host.composer.submit()
        await wait_for(lambda: not host.composer.submission_pending)

    async def steer(text, expected):
        host.composer.set_text(text)
        host.surface.tree.router.dispatch_input(Event("input.key.pressed", source="test", payload={"key": "Ctrl+S"}))
        await wait_for(lambda: expected in host.notices.history_text())
        await wait_for(lambda: not host.composer.submission_pending)

    try:
        await wait_for(lambda: host.composer.tree is not None)
        draft = "Keep the review focused."
        await steer(draft, "No active recorded turn that supports steering")
        assert host.composer.value == draft and not turns and not host.followups.entries
        await submit("first.py")
        await wait_for(lambda: host.pending is not None, timeout=20)
        await steer(draft, "Steering receipt unavailable")
        assert host.composer.value == draft and not host.pending.done()
        assert len(queued_steering(turns[0])) == 1
        await submit("/deny 1")
        await wait_for(lambda: host.turn.done(), timeout=20)
        await submit("second.py")
        await wait_for(lambda: host.decision_id == 2 and host.pending is not None, timeout=20)
        await submit(f"/steer {draft}")
        assert not host.composer.value and not host.pending.done()
        assert len(written) == 1 and written[0]["turn_id"] == turns[0].id
        assert turns[0].steering_steps[0][0]["command_id"] == written[0]["command_id"]
        assert queued_steering(turns[1]) == []
    finally:
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("refresh", [False, True])
async def test_owner_cancel_during_recorded_admission_stops_before_dispatch(tmp_path, refresh):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.turn_cancellation import run_cancellable

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turn = CodingReceipts(journal, workspace, parent="owner")
    first = CodingReceipts(journal, workspace, parent="owner") if refresh else turn
    preparing, release = asyncio.Event(), asyncio.Event()
    requests = []

    async def unexpected_dispatch():
        pytest.fail("An owner stop submitted during admission must precede model dispatch")

    class Session(ReviewSession):
        async def _chat(self, prompt):
            self.ui.recorded_turn_preparing(first)
            preparing.set()
            await release.wait()
            if refresh:
                self.ui.recorded_turn_preparing(turn)
            await turn.open_interactive(llmcore_session_id="owner", display_prompt=prompt)
            await self.ui.recorded_turn_started(turn)
            request, _ = await run_cancellable(turn, unexpected_dispatch)
            requests.append(request)
            self.ui.recorded_turn_cancelled()

    host = WairuAvui(Session(), HeadlessBackend(HeadlessConfig(Size(80, 24))))
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: host.composer.tree is not None)
        host.submit("Start the review", lambda *_: None)
        await asyncio.wait_for(preparing.wait(), 4)
        acknowledgement = []
        host.submit("/cancel", lambda *args: acknowledgement.append(args))
        assert acknowledgement == []
        release.set()
        # The stop must precede dispatch. Its acknowledgement also waits for
        # the durable admission and cancellation receipts on the test volume.
        await asyncio.wait_for(host.turn, 20)
        assert acknowledgement == [(True, "")]
        [request] = requests
        assert request["at"] == turn.tail == 1
    finally:
        release.set()
        host.app.stop(reason="test complete")
        await run


async def test_file_picker_and_quote_preserve_caret_and_foreground_approval(tmp_path, monkeypatch):
    from dataclasses import replace

    from avui.runtime import EventEmitter, VirtualClock

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "spec v2.md"
    source.write_text("A file the agent can read")
    (tmp_path / "spec archive.md").write_text("Previous draft")
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "file-picker-test")

    def key(chord):
        backend.push_event(emitter.emit("input.key.pressed", {"key": chord, "repeat": False}))

    try:
        await wait_for(lambda: host.composer.mounted)
        host.submit("Review the change", lambda *_: None)
        await wait_for(lambda: host.pending is not None)
        pending = host.pending
        draft = "First line\nCafe\u0301 @spec after"
        host.composer.set_text(draft)
        host.composer.move_document_edge(True)
        cursor = replace(host.composer.cursor, grapheme=10)
        host.composer.set_cursor(cursor)

        key("Tab")
        await wait_for(lambda: host.file_picker is not None and host.file_picker.rows)
        key("Ctrl+C")
        await wait_for(lambda: host.file_picker is None)
        assert host.composer.value == draft and host.composer.cursor == cursor
        assert host.pending is pending and not pending.done()

        key("Tab")
        await wait_for(lambda: host.file_picker is not None and host.file_picker.rows)
        picker = host.file_picker
        assert picker.rows == ("spec archive.md", "spec v2.md")
        backend.push_event(emitter.emit("input.text", {"text": " v2"}))
        await wait_for(lambda: picker.rows == ("spec v2.md",))
        assert host.composer.value == draft and host.composer.cursor == cursor
        key("Enter")
        await wait_for(lambda: host.file_picker is None)
        assert host.composer.value == 'First line\nCafe\u0301 @"spec v2.md" after'
        assert host.pending is pending and not host.turn.done()

        host.composer.set_text('/quote "spec v2.md" 1')
        assert host.composer.submit()
        await wait_for(lambda: not host.composer.submission_pending and host.composer.value.startswith("Quoted"))
        staged = host.composer.value
        assert "1|A file the agent can read" in staged and not host.followups.entries
        assert host.pending is pending and not pending.done()
        source.write_text("Changed after the quote")
        assert host.composer.submit()
        await wait_for(lambda: bool(host.followups.entries))
        [followup] = host.followups.entries
        assert followup.text == staged
        assert host.pending is pending and not pending.done()
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_slash_completion_preserves_model_arguments_after_the_caret():
    from dataclasses import replace

    from avui.runtime import EventEmitter, VirtualClock

    from wairu.repl.commands import REPLCommandHandler

    model = "thinkingmachines/inkling-2-mini"
    session = ReviewSession()
    session.get_session_info = lambda: {"provider": "openrouter", "model": model}
    session._completion_providers = {"openrouter": {"type": "openrouter", "default_model": model}}
    session._command_handler = REPLCommandHandler(session)
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "slash-completion-test")

    def key(chord):
        backend.push_event(emitter.emit("input.key.pressed", {"key": chord, "repeat": False}))

    try:
        await wait_for(lambda: host.composer.mounted)
        prefix, suffix = "/model openrouter:thinkingmachines/inkling-2-mi", " --effort high"
        host.composer.set_text(prefix + suffix)
        host.composer.set_cursor(replace(host.composer.cursor, grapheme=len(prefix)))
        key("Tab")
        complete = f"/model openrouter:{model}"
        await wait_for(lambda: host.composer.value == complete + suffix)
        assert host.composer.cursor.grapheme == len(complete)
        assert not host.composer.submission_pending

        host.composer.undo()
        assert host.composer.value == prefix + suffix

        host.composer.set_text("/provider che")
        host.composer.move_document_edge(True)
        key("Tab")
        await wait_for(lambda: host.composer.value == "/provider check ")
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_file_drop_does_not_stage_a_partial_selection(tmp_path, monkeypatch):
    from avui.runtime import EventEmitter, VirtualClock

    from wairu.tui.clipboard import ClipboardFiles

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    outside = tmp_path / "outside.txt"
    outside.write_text("Outside the workspace")
    image = workspace / "first.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nfixture")

    monkeypatch.setattr("wairu.tui.avui_app.clipboard_helpers", lambda: (("fixture", "fixture"),))

    async def clipboard(*_args, **_kwargs):
        return ClipboardFiles((image, outside))

    monkeypatch.setattr("wairu.tui.avui_app.read_clipboard", clipboard)

    class Session(ReviewSession):
        staged_images = ()

        def append_prepared_draft_images(self, images):
            self.staged_images += tuple(images)

    session = Session()
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "file-clipboard-test")
    try:
        await wait_for(lambda: host.composer.mounted)
        host.composer.set_text("Keep this draft")
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Ctrl+V", "repeat": False}))
        await wait_for(lambda: host.followup_action is not None and host.followup_action.done())
        assert host.composer.value == "Keep this draft"
        assert not session.staged_images and not host.followups.entries and host.turn is None
        await wait_for(lambda: "inside the current workspace" in backend.plain_text())
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_clipboard_image_does_not_follow_a_moved_caret(tmp_path, monkeypatch):
    from avui.runtime import EventEmitter, VirtualClock

    from wairu.sessions.handoff_images import encode_draft_image
    from wairu.tui.clipboard import ClipboardImage

    entered, release = asyncio.Event(), asyncio.Event()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.tui.avui_app.clipboard_helpers", lambda: (("fixture", "fixture"),))

    async def read(*_args, **_kwargs):
        entered.set()
        await release.wait()
        return ClipboardImage(b"\x89PNG\r\n\x1a\nfixture", "image/png")

    monkeypatch.setattr("wairu.tui.avui_app.read_clipboard", read)

    class Session(ReviewSession):
        staged_images = ()

        async def stage_clipboard_image(self, data, media_type, *, accept):
            assert accept()
            self.staged_images += (encode_draft_image(data, expected_type=media_type),)

    session = Session()
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "clipboard-test")

    def paste():
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Ctrl+V", "repeat": False}))

    try:
        await wait_for(lambda: host.composer.mounted)
        host.submit("Review the changes", lambda *_: None)
        await wait_for(lambda: host.pending is not None)
        approval = host.pending
        host.composer.set_text("An unsent prompt")
        host.composer.move_document_edge(True)
        paste()
        await asyncio.wait_for(entered.wait(), 4)
        host.composer.move_document_edge(False)
        release.set()
        await wait_for(lambda: not host._queue_busy())
        assert not session.staged_images and host.composer.value == "An unsent prompt"
        assert host.pending is approval and not approval.done()

        paste()
        await wait_for(lambda: bool(session.staged_images))
        assert host.composer.value == "An unsent prompt"
        assert host.pending is approval and not approval.done()
        assert not host.followups.entries
    finally:
        release.set()
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("darwin", [False, True])
async def test_live_image_followup_waits_for_vision_and_preserves_the_next_draft(darwin):
    image = {"data": "YWJj", "media_type": "image/png"}
    later = {"data": "ZGVm", "media_type": "image/png"}
    chats = []

    class Session(ReviewSession):
        active_engine = "darwin" if darwin else "lite"
        vision = False
        staged_images = ()

        async def stage_draft_image(self, path):
            self.staged_images += (image if path == "screen detail.png" else later,)

        def remove_staged_image(self, position):
            self.staged_images = self.staged_images[position:]

        def release_staged_images(self, selected):
            assert self.staged_images[:len(selected)] == selected
            self.staged_images = self.staged_images[len(selected):]

        def check_draft_image_route(self, prompt):
            if not self.vision:
                raise ValueError("Choose a vision route")

        async def _chat(self, prompt, *, draft_images=None):
            chats.append((prompt, draft_images))
            if darwin:
                if len(chats) == 1:
                    self.ui.restore_unsent_draft(prompt)
                    return False
                self.ui.darwin_turn_started(SimpleNamespace(
                    opening={"terminal_images": [{}]}, writer=SimpleNamespace(tail=1),
                ))
            return True

    session = Session()
    host = WairuAvui(session, HeadlessBackend(HeadlessConfig(Size(94, 24))))
    run = asyncio.create_task(host.run())

    async def submit(command):
        host.composer.set_text(command)
        assert host.composer.submit()
        await wait_for(lambda: not host.composer.submission_pending)

    try:
        await wait_for(lambda: host.composer.mounted)
        await submit('/image "screen detail.png"')
        assert "1 staged image" in host.image_status.text and session.staged_images == (image,)
        await submit("/image remove 1")
        assert not host.image_status.text and not session.staged_images
        await submit('/image "screen detail.png" Let\'s inspect the screenshot.')
        await wait_for(lambda: host.followups.entries and host.followups.entries[0].state == "paused")
        assert not chats and not session.staged_images

        await submit("/image next.png")
        session.vision = True
        await submit("/queue resume")
        await wait_for(lambda: host.turn is not None and host.turn.done() and chats)
        if darwin:
            [refused] = host.followups.entries
            assert refused.text == "Let's inspect the screenshot." and refused.state == "paused"
            assert host.followups.live_images(refused) == (image,)
            assert not host.composer.value
            await submit("/queue resume")
            await wait_for(lambda: len(chats) == 2 and not host.followups.entries)
            assert chats.pop() == ("Let's inspect the screenshot.", (image,))
        assert chats == [("Let's inspect the screenshot.", (image,))]
        assert session.staged_images == (later,) and "1 staged image" in host.image_status.text
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_composer_queues_only_submitted_prompts_and_can_remove_and_resume_them():
    from avui.runtime import EventEmitter, VirtualClock

    active = asyncio.Event()
    sent = []

    class Session(ReviewSession):
        async def _chat(self, prompt):
            sent.append(prompt)
            if prompt == "First turn":
                active.set()
                await self.ui.approve(SimpleNamespace(name="patch_file"), {"path": "parser.py"})
            self.ui.assistant_message(f"Finished {prompt}")
            return True

    backend = HeadlessBackend(HeadlessConfig(Size(80, 24)))
    host = WairuAvui(Session(), backend)
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "followup-queue-test")

    def press(key):
        backend.push_event(emitter.emit("input.key.pressed", {"key": key, "repeat": False}))

    async def submit(text):
        host.composer.set_text(text)
        assert host.composer.submit()
        await wait_for(lambda: not host.composer.submission_pending)

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        await submit("First turn")
        await asyncio.wait_for(active.wait(), 4)
        await wait_for(lambda: "/allow 1" in backend.plain_text())
        await submit("/queue pause")
        await wait_for(lambda: "Follow-ups paused · queue is empty" in backend.plain_text())
        await submit("Keep this follow-up")
        await submit("/queue add Remove this follow-up")
        await submit("Keep this later follow-up")
        await wait_for(lambda: "3 paused" in backend.plain_text())
        _, removed, later = host.followups.entries
        pending = host.pending
        host.composer.set_text("An unsent draft")
        caret = host.composer.cursor
        press("Alt+Q")
        await wait_for(lambda: host.followup_manager is not None)
        manager = host.followup_manager
        await wait_for(lambda: manager.router is not None and host.surface.tree.focused_widget is manager.choices)
        press("Down")
        await wait_for(lambda: manager.choices.cursor_key == removed.turn_id)
        press("Delete")
        await wait_for(lambda: manager.choices.cursor_key == later.turn_id and manager.task is None)
        press("Enter")
        await wait_for(lambda: host.followup_editor is not None)
        editor = host.followup_editor.children[1]
        await wait_for(lambda: host.surface.tree.focused_widget is editor and "Enter saves" in backend.plain_text())
        assert editor.value == "Keep this later follow-up"
        edited = "Run this FIRST\nCompare the result"
        editor.set_text(edited)
        assert editor.submit()
        await wait_for(lambda: host.followup_editor is None and manager.task is None)
        assert host.followups.entries[1].turn_id == later.turn_id
        press("Alt+Up")
        await wait_for(lambda: manager.task is None and manager.snapshot.entries[0].turn_id == later.turn_id)
        press("Esc")
        await wait_for(lambda: host.followup_manager is None)
        assert host.pending is pending and not pending.done()
        assert host.composer.value == "An unsent draft" and host.composer.cursor == caret
        await submit("/allow 1")
        await wait_for(lambda: host.turn.done())
        assert sent == ["First turn"]
        await submit("/queue manage")
        await wait_for(lambda: host.followup_manager is not None)
        manager = host.followup_manager
        await wait_for(lambda: manager.router is not None and host.surface.tree.focused_widget is manager.choices)
        press("Space")
        await wait_for(lambda: not manager.snapshot.paused and manager.task is None)
        assert sent == ["First turn"]
        press("Esc")
        await wait_for(lambda: host.followup_manager is None)
        host.composer.set_text("An unsent draft")
        await wait_for(lambda: "Finished Keep this follow-up" in backend.plain_text())
        assert sent == ["First turn", edited, "Keep this follow-up"]
        assert host.composer.value == "An unsent draft"
        assert len(host.followups.entries) == 0 and host.followup_status.text == ""
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_upcoming_goal_manager_reorders_edits_and_removes_saved_objectives(tmp_path):
    from avui.runtime import Event

    from wairu.repl.session import REPLSession
    from wairu.sessions.conversation_goals import ConversationGoal
    from wairu.sessions.journal import SessionJournal

    goal = ConversationGoal(SessionJournal(tmp_path / "journal"), str(tmp_path), "owner")
    goal.control("start", "Current work")
    goal.change_upcoming("add", value="First upcoming objective")
    goal.change_upcoming("add", value="Second upcoming objective")

    class Session(ReviewSession):
        active_engine = "lite"
        _record_coding_turns = True
        response_schema = None
        upcoming_goals = REPLSession.upcoming_goals

        def _conversation_goal(self):
            return goal

    host = WairuAvui(Session(), HeadlessBackend(HeadlessConfig(Size(80, 24))))
    run = asyncio.create_task(host.run())

    def key(value):
        host.surface.tree.router.dispatch_input(Event("input.key.pressed", source="test", payload={"key": value}))

    try:
        await wait_for(lambda: host.composer.mounted)
        host.composer.set_text("/goal next manage")
        assert host.composer.submit()
        await wait_for(lambda: host.goal_queue is not None and bool(host.goal_queue.key_handlers))
        view = host.goal_queue
        key("Down")
        key("Space")
        key("Up")
        await wait_for(lambda: view.pending is None)
        assert [entry["objective"] for entry in goal.upcoming()] == [
            "Second upcoming objective", "First upcoming objective",
        ]
        key("e")
        assert view.editor.value == "Second upcoming objective"
        assert host.surface.tree.focused_widget is view.editor
        view.editor.set_text("Edited objective\nWith a second line")
        assert view.editor.submit()
        await wait_for(lambda: view.pending is None)
        assert goal.upcoming()[0]["objective"] == "Edited objective\nWith a second line"
        key("d")
        await wait_for(lambda: view.pending is None)
        assert [entry["objective"] for entry in goal.upcoming()] == ["First upcoming objective"]
        key("Esc")
        await wait_for(lambda: host.goal_queue is None)
        assert host.surface.tree.focused_widget is host.composer
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_busy_goal_journal_keeps_the_goal_armed_and_followups_moving(tmp_path, monkeypatch):
    import sqlite3
    from threading import Event

    from wairu.repl.session import REPLSession
    from wairu.sessions.conversation_goals import ConversationGoal
    from wairu.sessions.journal import SessionJournal

    goal = ConversationGoal(SessionJournal(tmp_path / "journal"), str(tmp_path), "owner")
    armed = goal.control("start", "Verify the original objective")["id"]
    next_round = goal.next_round
    selection = next_round(armed)
    unlocked = Event()
    started, finish = asyncio.Event(), asyncio.Event()
    failures, sent, admitted = [], [], []

    def read_round(goal_id):
        if not unlocked.is_set():
            failures.append(goal_id)
            exc = sqlite3.OperationalError("database is locked")
            exc.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise exc
        return next_round(goal_id)

    monkeypatch.setattr(goal, "next_round", read_round)

    class Session(ReviewSession):
        conversation_goal_armed = armed
        _record_coding_turns = True
        response_schema = None
        _can_run_conversation_goals = REPLSession._can_run_conversation_goals
        next_conversation_goal_round = REPLSession.next_conversation_goal_round

        def _conversation_goal(self):
            return goal

        def _recorded_notice(self, text):
            self.ui.system(text)

        async def run_conversation_goal_round(self, round_):
            admitted.append(round_)
            self.conversation_goal_armed = None
            return True

        async def _chat(self, text):
            sent.append(text)
            if text == "First prompt":
                started.set()
                await finish.wait()
            return True

    backend = HeadlessBackend(HeadlessConfig(Size(110, 28)))
    session = Session()
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())

    async def submit(text):
        host.composer.set_text(text)
        assert host.composer.submit()
        await wait_for(lambda: not host.composer.submission_pending)

    try:
        await wait_for(lambda: host.composer.mounted and (
            "Conversation goal is waiting for the journal" in backend.plain_text()
            or "Conversation goal stopped" in backend.plain_text()
        ))
        assert session.conversation_goal_armed == armed
        await wait_for(lambda: len(failures) >= 2)
        assert backend.plain_text().count("Conversation goal is waiting for the journal") == 1
        await submit("First prompt")
        await asyncio.wait_for(started.wait(), 4)
        await submit("Queued prompt")
        assert [row.text for row in host.followups.entries] == ["Queued prompt"]
        finish.set()
        await wait_for(lambda: sent == ["First prompt", "Queued prompt"] and not host.followups.entries)
        assert admitted == []
        unlocked.set()
        await wait_for(lambda: admitted == [selection])
        assert set(failures) == {armed}
    finally:
        unlocked.set()
        finish.set()
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("interrupt", [False, True], ids=["failed", "cancelled"])
async def test_incomplete_foreground_turn_pauses_waiting_followup(interrupt):
    started, finish = asyncio.Event(), asyncio.Event()
    sent = []

    class Session(ReviewSession):
        async def _chat(self, prompt):
            sent.append(prompt)
            if prompt == "First turn":
                started.set()
                await finish.wait()
                return False
            return True

    backend = HeadlessBackend(HeadlessConfig(Size(80, 24)))
    host = WairuAvui(Session(), backend)
    run = asyncio.create_task(host.run())

    async def submit(text):
        host.composer.set_text(text)
        assert host.composer.submit()
        await wait_for(lambda: not host.composer.submission_pending)

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        await submit("First turn")
        await asyncio.wait_for(started.wait(), 4)
        await submit("Waiting turn")
        if interrupt:
            await submit("/cancel")
        else:
            finish.set()
        await wait_for(lambda: "1 paused" in backend.plain_text() and host.turn.done())
        assert sent == ["First turn"]
        await submit("/queue resume")
        await wait_for(lambda: sent == ["First turn", "Waiting turn"] and host.turn.done())
    finally:
        finish.set()
        host.app.stop(reason="test complete")
        await run


async def test_tasks_opens_worker_and_live_job_output_during_an_approval(tmp_path, monkeypatch):
    import sys
    import time
    from threading import Event as ThreadEvent

    from avui.runtime import Event

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.process_jobs import ProcessJobs
    from wairu.sessions.swarm_addresses import read_worker_message
    from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
    from wairu.sessions.tasks import ConversationTasks

    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    swarm = SwarmReceipts(journal, str(tmp_path), "provider-session")
    await swarm.record("open", "batch.opened", {
        "version": 1, "session_id": swarm.parent, "items": ["Parser", "Emitter"], "description": "Concurrent review",
        "member_control": 1, "steering": 1, "generation_deadline": time.time() + 300,
    })
    jobs = ProcessJobs(journal, tmp_path, "conversation")
    job = await asyncio.to_thread(
        jobs.start, [sys.executable, "-c", "import sys; print('Retained job output'); "
                    "print('Retained error output', file=sys.stderr)"], label="Build fixtures",
    )
    backend = HeadlessBackend(HeadlessConfig(Size(84, 24)))
    session = ReviewSession()
    session.session_id = "conversation"
    session.llmcore_session_id = "provider-session"
    session._swarm = SimpleNamespace(journal=journal)
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    approval = None

    def key(value):
        host.surface.tree.router.dispatch_input(Event("input.key.pressed", source="test", payload={"key": value}))

    def text(value):
        host.surface.tree.router.dispatch_input(Event("input.text", source="test", payload={"text": value}))

    def choose(view, identifier, keys):
        view.selection.move_cursor_edge(False)
        view.selection.move_cursor(list(keys).index(identifier))
        assert view.selection.activate_cursor()

    try:
        await wait_for(lambda: host.surface.tree is not None)
        approval = asyncio.create_task(host.approve(SimpleNamespace(name="patch_file"), {"path": "parser.py"}))
        await wait_for(lambda: host.pending is not None)
        host.composer.set_text("/tasks")
        assert host.composer.submit()
        await wait_for(lambda: "Concurrent review" in backend.plain_text() and "Build fixtures" in backend.plain_text())
        view = host.task_browser
        choose(view, f"swarm:{swarm.id}", view.rows)
        await wait_for(lambda: "Emitter" in backend.plain_text())
        choose(view, f"{swarm.id}/1", view.nodes)
        await swarm.record("result-1", "member.result", {
            "ordinal": 1, "result": {"ok": True, "summary": "Worker found a missing return."},
        })
        await wait_for(lambda: "Worker found a missing return." in backend.plain_text())
        text("v")
        await wait_for(lambda: "Wait for the current turn before opening a council." in backend.plain_text())
        assert host.picker is None and not approval.done()
        worker_id = f"{swarm.id}/2"
        choose(view, worker_id, view.nodes)
        text("m")
        await wait_for(lambda: host.surface.tree.focused_widget is view.editor)
        assert view.message_target.position == worker_id and view.message_target.generation == 1
        send = view.store.message_worker
        message_ids = []

        def lose_first_acknowledgment(target, message_id, draft):
            receipt = send(target, message_id, draft)
            message_ids.append(message_id)
            if len(message_ids) == 1:
                raise OSError("Acknowledgment interrupted")
            return receipt

        monkeypatch.setattr(view.store, "message_worker", lose_first_acknowledgment)
        draft = "Review carefully"
        for char in draft:
            text(char)
        assert view.editor.value == draft
        key("Enter")
        await wait_for(lambda: "Acknowledgment interrupted" in backend.plain_text() and not view.editor.submission_pending)
        assert view.editor.value == draft
        key("Enter")
        await wait_for(lambda: "Queued message" in backend.plain_text() and view.message_target is None)
        assert len(message_ids) == 2 and message_ids[0] == message_ids[1]
        queued = await asyncio.to_thread(
            read_worker_message, journal, str(tmp_path), swarm.parent, worker_id, message_ids[0],
        )
        assert queued["state"] == "queued" and queued["text"] == draft and queued["target"] == worker_id
        roster = await asyncio.to_thread(read_swarm, journal, str(tmp_path), swarm.id)
        assert [len(member.get("messages", ())) for member in roster["members"]] == [0, 1]
        with pytest.raises(ValueError, match="another worker"):
            view.store.worker_message_text(f"{swarm.id}/1", queued["sequence"])
        other = ConversationTasks(journal, tmp_path, "other", "unrelated")
        with pytest.raises(ValueError, match="this conversation"):
            other.worker_message_text(worker_id, queued["sequence"])
        assert draft not in backend.plain_text()

        roster_read = view.store.swarm
        poll_started, release_poll = ThreadEvent(), ThreadEvent()
        next_poll_started, release_next_poll = ThreadEvent(), ThreadEvent()

        def delay_poll(batch):
            if not poll_started.is_set():
                snapshot = roster_read(batch)
                poll_started.set()
                assert release_poll.wait(10), "the first roster poll was not released"
                return snapshot
            if release_poll.is_set():
                next_poll_started.set()
                assert release_next_poll.wait(10), "the next roster poll was not released"
            return roster_read(batch)

        with monkeypatch.context() as polling:
            polling.setattr(view.store, "swarm", delay_poll)
            try:
                await wait_for(poll_started.is_set)
                choose(view, worker_id, view.nodes)
                text("i")
                await wait_for(lambda: "Worker 2 inbox" in backend.plain_text())
                assert draft not in backend.plain_text()
                assert view.selection.cursor_key == queued["sequence"]
                key("Enter")
                await wait_for(lambda: draft in backend.plain_text() and host.surface.tree.focused_widget is view.detail)
                assert "from operator" in backend.plain_text() and not approval.done()

                second = await asyncio.to_thread(
                    send, view.message_targets[worker_id], "second-note", "Check edge cases too",
                )
                text("r")
                await wait_for(lambda: len(view.message_inboxes[worker_id]) == 2)
                release_poll.set()
                await wait_for(next_poll_started.is_set)
                assert len(view.message_inboxes[worker_id]) == 2
            finally:
                release_poll.set()
                release_next_poll.set()
        assert view.selection.model.at(0)["label"] == f"#{second['sequence']} · g1 · queued"
        assert draft in backend.plain_text() and "Check edge cases too" not in backend.plain_text()
        assert view.selection.cursor_key == queued["sequence"]
        key("Esc")
        await wait_for(lambda: view.inbox_position is None and draft not in backend.plain_text())

        choose(view, worker_id, view.nodes)
        text("c")
        await wait_for(lambda: "Stop requested for worker 2" in backend.plain_text())
        roster = await asyncio.to_thread(read_swarm, journal, str(tmp_path), swarm.id)
        assert [member["state"] for member in roster["members"]] == ["completed", "stop_requested"]
        text("i")
        await wait_for(lambda: f"#{second['sequence']} · g1 · parked" in backend.plain_text())
        key("Enter")
        await wait_for(lambda: "Check edge cases too" in backend.plain_text())
        key("Esc")
        await wait_for(lambda: view.inbox_position is None)
        key("Esc")
        await wait_for(lambda: "Build fixtures" in backend.plain_text() and view.batch is None)
        choose(view, f"job:{job['job_id']}", view.rows)
        await wait_for(lambda: "Retained job output" in backend.plain_text())
        assert host.surface.tree.focused_widget is view.output.body
        key("Esc")
        await wait_for(lambda: "Build fixtures" in backend.plain_text() and view.output is None)
        assert view.selection.cursor_key == f"job:{job['job_id']}"
        text("s")
        await wait_for(lambda: "Retained error output" in backend.plain_text())
        key("Esc")
        await wait_for(lambda: view.output is None)
        key("Esc")
        await wait_for(lambda: host.task_browser is None and host.surface.tree.focused_widget is host.composer)
        assert not approval.done()
        host.composer.set_text("/deny 1")
        assert host.composer.submit()
        assert await approval is False
    finally:
        if approval is not None and not approval.done():
            approval.cancel()
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize(("worker_choices", "templated"), [(False, False), (True, False), (True, True)])
async def test_guided_swarm_launch_keeps_assignments_and_request_after_a_queue_error(
    tmp_path, monkeypatch, worker_choices, templated,
):
    import importlib
    import shlex

    from avui.runtime import Event

    from wairu.repl.route_picker import ProviderChoice, RouteChoice
    from wairu.sessions.process_jobs import ProcessJobs

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    calls = []

    def start(jobs, argv, **options):
        calls.append((jobs.owner, argv, options))
        if len(calls) == 1:
            raise OSError("Queue acknowledgment unavailable")
        return {"job_id": options["job_id"]}

    monkeypatch.setattr(ProcessJobs, "start", start)

    class Session(ReviewSession):
        session_id = "guided-owner"
        config_path = None
        _recorded_budget = "conversation-budget"
        model = "thinkingmachines/inkling-2-mini"

        def get_session_info(self):
            return {"provider": "openrouter", "model": self.model}

    session = Session()
    session._swarm = SimpleNamespace(enabled=True, budget_id="inherited-budget")
    from wairu.sessions.swarm_roles import REVIEW

    # Import the plugin before replacing the role lookup. It keeps its own
    # reference to the lookup, which must survive this fixture's teardown.
    importlib.import_module("wairu.plugins.swarm")
    monkeypatch.setattr("wairu.sessions.swarm_roles.bind_worker",
                        lambda _, role: SimpleNamespace(
                            descriptor=SimpleNamespace(id=role.partition("@")[0], output=REVIEW), sha256="1" * 64,
                        ))
    if worker_choices:
        from wairu.tui import route_picker

        provider_opening, provider_ready = asyncio.Event(), asyncio.Event()
        prepared_providers = []

        async def providers(_session):
            return [ProviderChoice("review", "environment")]

        async def prepare(_session, provider, *, detached):
            assert provider == "review" and detached
            provider_opening.set()
            await provider_ready.wait()
            prepared_providers.append(provider)

        monkeypatch.setattr(route_picker, "provider_choices", providers)
        monkeypatch.setattr(route_picker, "prepare_provider_selection", prepare)
        monkeypatch.setattr(route_picker, "model_picker_options", lambda *_args, **_kwargs: (
            {"gateway/worker-model": ()}, {"gateway/worker-model": "gateway/worker-model"},
        ))
        monkeypatch.setattr(route_picker, "catalog_status", lambda *_args: None)
        monkeypatch.setattr(route_picker, "model_preview", lambda *_args, **_kwargs: ())
        monkeypatch.setattr(route_picker, "worker_effort_choices", lambda *_args, **_kwargs: ("default", "high"))
        monkeypatch.setattr(route_picker, "detached_route_choice",
                            lambda _session, provider, model, *, effort, **_: RouteChoice(provider, model, effort))
        monkeypatch.setattr("wairu.sessions.swarm_roles.worker_catalog",
                            lambda _: [{"id": "pack/roles/reviewer", "output": REVIEW}])
    backend = HeadlessBackend(HeadlessConfig(Size(100, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    def key(value):
        host.surface.tree.router.dispatch_input(Event("input.key.pressed", source="test", payload={"key": value}))

    try:
        await wait_for(lambda: host.composer.tree is not None)
        assignments = ("Inspect 'quoted input'.\nCheck the next line too.", "Review 検証 in src/one file.py.")
        template = "Review this item carefully:\n{{item}}\nFinished with {{item}}." if templated else "{{item}}"
        index = "review@" + "a" * 32
        options = f" --code-index {index}" if worker_choices else ""
        if templated:
            assignments = (assignments[0] + "\n\nKeep {{item}} literal.", assignments[1])
            options += " " + shlex.join(["--draft", "--template", template, *(
                word for assignment in assignments for word in ("--item", assignment)
            )])
        host.composer.set_text("/swarm launch --role reviewers/regression" + options)
        assert host.composer.submit()
        await wait_for(lambda: "Workspace budget inherited-budget" in backend.plain_text())
        view = host.swarm_launch_view
        assert "openrouter:thinkingmachines/inkling-2-mini" in backend.plain_text()
        if worker_choices:
            assert "Index review@" in backend.plain_text()
        assert not calls
        session._recorded_budget = "later-budget"
        session._swarm.budget_id = "later-swarm-budget"
        session.model = "different-model"

        divider = "\n \n"
        if templated:
            divider = view.assignment_divider
            assert view.editor.value == divider.join(assignments)
        draft = divider.join(assignments)
        if not templated:
            view.editor.set_text(draft)
        expected = {"model": "openrouter/thinkingmachines/inkling-2-mini", "role": "reviewers/regression"}
        if worker_choices:
            async def open_provider_picker():
                key("Enter")
                await wait_for(lambda: view.model_picker is not None and view.model_picker.provider_page is not None
                               and view.model_picker.pending is None)

            key("F2")
            await wait_for(lambda: host.surface.tree.focused_widget is view.roster)
            if templated:
                key("F8")
                await wait_for(lambda: "Expanded worker assignment" in backend.plain_text())
                assert "Keep {{item}} literal." in backend.plain_text()
                key("Esc")
                await wait_for(lambda: host.surface.tree.focused_widget is view.roster)
            await open_provider_picker()
            key("Enter")
            await asyncio.wait_for(provider_opening.wait(), 4)
            provider_ready.set()
            key("Esc")
            await wait_for(lambda: view.model_picker is None and host.surface.tree.focused_widget is view.roster)
            assert prepared_providers == []
            assert view.editor.value == draft and not view.model_overrides
            await view._picker_cleanup

            await open_provider_picker()
            key("Enter")
            await wait_for(lambda: "Choose a model on review" in backend.plain_text())
            key("Enter")
            await wait_for(lambda: "Choose effort" in backend.plain_text())
            key("Down")
            key("Enter")
            await wait_for(lambda: view.model_picker is None and "review:gateway/worker-model?effort=high" in backend.plain_text())
            key("F3")
            await wait_for(lambda: "Choose role for worker 1" in backend.plain_text())
            view.roster.move_cursor(2)
            key("Enter")
            await wait_for(lambda: "pack/roles/reviewer" in backend.plain_text() and view.choice_worker is None)
            key("Esc")
            await wait_for(lambda: host.surface.tree.focused_widget is view.editor)
            assert view.editor.value == draft
            assignments = assignments[::-1]
            draft = divider.join(assignments)
            view.editor.set_text(draft)
            expected = {
                "code_index": index,
                "member_models": ["openrouter/thinkingmachines/inkling-2-mini", "review/gateway/worker-model?effort=high"],
                "member_roles": ["reviewers/regression", "pack/roles/reviewer@" + "1" * 64],
            }
        assert view.editor.submit()
        await wait_for(lambda: "Queue acknowledgment unavailable" in backend.plain_text()
                       and not view.editor.submission_pending)
        assert view.editor.value == draft
        assert view.editor.submit()
        await wait_for(lambda: host.swarm_launch_view is None and "Background swarm" in backend.plain_text())
        assert calls[0] == calls[1]
        owner, argv, options = calls[0]
        assert owner == session.session_id and "--budget=inherited-budget" in argv
        assert options["swarm_input"] == {
            "description": "Operator review", "prompt_template": template, "items": list(assignments),
            **expected,
        }
        assert not any("quoted input" in part or "one file.py" in part or "Finished with" in part for part in argv)
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_git_swarm_draft_previews_and_queues_the_captured_patch(tmp_path, monkeypatch):
    import subprocess
    from avui.runtime import Event

    from wairu.sessions.journal import default_journal
    from wairu.sessions.process_jobs import ProcessJobs

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    subprocess.run(["git", "init", "-q"], check=True)
    files = [tmp_path / "a.txt", tmp_path / "b.txt"]
    for path in files:
        path.write_text("original\n")
    subprocess.run(["git", "add", "--", *(path.name for path in files)], check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "original"], check=True)
    for path in files:
        path.write_text(f"captured text for {path.name}\n")
    jobs = []
    start_job = ProcessJobs.start

    def start(store, argv, **options):
        jobs.append((argv, options))
        return start_job(store, argv, **options)

    monkeypatch.setattr(ProcessJobs, "start", start)
    monkeypatch.setattr(ProcessJobs, "_launch_supervisor", lambda *_, **__: None)
    session = ReviewSession()
    session.session_id, session.config_path = "owner", None
    session.get_session_info = lambda: {"provider": "fixture", "model": "review"}
    backend = HeadlessBackend(HeadlessConfig(Size(112, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())

    def key(value):
        host.surface.tree.router.dispatch_input(Event("input.key.pressed", source="test", payload={"key": value}))

    try:
        await wait_for(lambda: host.composer.tree is not None)
        host.composer.set_text("/swarm launch --changes HEAD --watch")
        assert host.composer.submit()
        await wait_for(lambda: host.swarm_launch_view is not None and "Captured Git changes" in backend.plain_text())
        view = host.swarm_launch_view
        assert view.editor.value == 'Review change for "a.txt"\n\nReview change for "b.txt"'
        assert jobs == []
        key("F2")
        await wait_for(lambda: host.surface.tree.focused_widget is view.roster)
        key("F8")
        await wait_for(lambda: "+captured text for a.txt" in backend.plain_text())
        files[0].write_text("different working copy after preview\n")
        key("Esc")
        await wait_for(lambda: view.patch_preview is None and host.surface.tree.focused_widget is view.roster)
        key("Esc")
        await wait_for(lambda: host.surface.tree.focused_widget is view.editor)
        assert view.editor.submit()
        await wait_for(lambda: host.swarm_launch_view is None)
        (argv, options), = jobs
        assert options["large_swarm_input"] is True
        first, second = options["swarm_input"]["items"]
        assert "+captured text for a.txt" in first and "+captured text for b.txt" in second
        assert "different working copy" not in first and not any("captured text" in part for part in argv)
        await wait_for(lambda: "Waiting for swarm admission" in backend.plain_text())
        job = options["job_id"]
        store = ProcessJobs(default_journal(), tmp_path, session.session_id)
        assert store.begin(job) is not None
        diagnostic = b"Provider rejected this test launch.\n"
        with store.output_connection() as connection:
            store.output(connection, job, {1: b"", 2: diagnostic})
        store.finish(job, "exited", returncode=2)
        await wait_for(lambda: "Swarm launch stopped" in backend.plain_text() and "exit 2" in backend.plain_text())
        key("s")
        await wait_for(lambda: diagnostic.decode().strip() in backend.plain_text())
        key("Esc")
        await wait_for(lambda: host.task_browser.output is None)
        key("Esc")
        await wait_for(lambda: host.task_browser is None)
        host.composer.set_text("/swarm")
        assert host.composer.submit()
        await wait_for(lambda: host.task_browser is not None
                       and host.surface.tree.focused_widget is host.task_browser.selection
                       and "Swarms" in backend.plain_text())
        key("Enter")
        await wait_for(lambda: host.task_browser.pending_launch == (options["swarm_review"]["batch"], job)
                       and "Swarm launch stopped" in backend.plain_text())
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_tasks_reads_the_original_report_after_retry(tmp_path, monkeypatch):
    from avui.runtime import Event
    from typer.testing import CliRunner

    from wairu.cli.commands.swarm import app as swarm_cli
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.sessions.swarm_view import swarm_batch_report
    from wairu.subagents import SubagentResult

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    batch = SwarmReceipts(default_journal(), str(tmp_path), "provider-session")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": batch.parent, "items": ["Review parser"], "description": "Parser review",
    })
    report = "First finding.\n" + "例🙂" * 950 + "\nFinding after the preview limit."
    await batch.member_event(1, SubagentResult(summary=report, error="First verifier stopped."))
    await batch.record("close", "batch.closed", {"state": "partial"})
    session = ReviewSession()
    session.session_id, session.llmcore_session_id = "conversation", batch.parent
    backend = HeadlessBackend(HeadlessConfig(Size(84, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    worker = f"{batch.id}/1"

    def send(value, kind="key.pressed"):
        payload = {"text" if kind == "text" else "key": value}
        host.surface.tree.router.dispatch_input(Event(f"input.{kind}", source="test", payload=payload))

    try:
        await wait_for(lambda: host.composer.tree is not None)
        host.composer.set_text("/tasks")
        assert host.composer.submit()
        await wait_for(lambda: "Parser review" in backend.plain_text())
        view = host.task_browser
        send("Enter")
        await wait_for(lambda: worker in view.result_targets and view.operation.done())
        send("Down")
        send("o", "text")
        await wait_for(lambda: view.result_page is not None)
        first = view.result_page
        assert first.count == 2 and first.ref.generation == 1

        batch.generation = 2
        await batch.record("resume", "batch.resumed", {"ordinals": [1]})
        await batch.member_event(1, SubagentResult(ok=True, summary="Replacement finding."))
        await batch.record("close", "batch.closed", {"state": "completed"})

        send("Right")
        await wait_for(lambda: view.result_page.number == 2 and "page 2/2" in backend.plain_text())
        second = view.result_page
        assert second.ref == first.ref and first.text + second.text == f"{report}\n\nError\nFirst verifier stopped."
        send("Esc")
        send("r", "text")
        await wait_for(lambda: len(view.result_targets[worker]) == 2 and view.operation.done())
        send("o", "text")
        await wait_for(lambda: view.result_page is not None and view.result_page.ref.generation == 2)
        assert view.result_page.text == "Replacement finding."
        send("[", "text")
        await wait_for(lambda: view.result_page.ref.generation == 1)
        assert view.result_page == first

        send("d", "text")
        send("]", "text")
        await wait_for(lambda: view.result_page.ref.generation == 2 and view.operation.done())
        send("d", "text")
        await wait_for(lambda: view.comparison is not None and "Compare swarm reports" in backend.plain_text())
        comparison = view.comparison
        assert [result.page.ref.generation for result in comparison.reports] == [1, 2]
        assert comparison.reports[0].page.state == "failed"
        assert comparison.reports[1].page.text == "Replacement finding."
        send("Right")
        await wait_for(lambda: comparison.reports[0].page.number == 2 and "page 2/2" in backend.plain_text())
        assert comparison.reports[0].page == second and comparison.reports[1].page.number == 1
        send("Tab")
        await wait_for(lambda: host.surface.tree.focused_widget is comparison.views[1])
        send("Esc")
        await wait_for(lambda: view.comparison is None and host.surface.tree.focused_widget is view.detail)

        terminal = swarm_batch_report("result", f"{batch.id} 1 --generation 1")
        command = first.ref.command(2, "/swarm")
        assert command in terminal and "Finding after the preview limit." not in terminal
        args = command.split()[1:]
        shell = CliRunner().invoke(swarm_cli, args)
        assert shell.exit_code == 0 and second.text in shell.output
        stale = CliRunner().invoke(swarm_cli, ["result", batch.id, "1", "--generation", "2", "--receipt", str(first.ref.receipt)])
        assert stale.exit_code == 2 and "receipt changed" in stale.output
        compare_args = [batch.id, "1@1", "1@2", "--left-page", "2"]
        compared = CliRunner().invoke(swarm_cli, ["compare", *compare_args])
        assert compared.exit_code == 0 and second.text in compared.output and "Replacement finding." in compared.output
        assert compared.output.strip() == swarm_batch_report("compare", " ".join(compare_args))

        host._finish_tasks(view)
        host.composer.set_text("/swarm find replacement finding")
        assert host.composer.submit()
        await wait_for(lambda: host.swarm_history is not None and host.inspection.done())
        assert host.swarm_history.selection.activate_cursor()
        await wait_for(lambda: host.swarm_roster is not None and host.swarm_roster.result_view is not None)
        report = host.swarm_roster.result_view.page
        assert report.ref.generation == 2 and report.text == "Replacement finding."
        send("a", "text")
        await wait_for(lambda: host.swarm_roster is None and host.swarm_history is None)
        assert report.quote() in host.composer.value
        assert "First verifier stopped" not in host.composer.value
        assert host.turn is None
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_tasks_retry_confirms_unknown_send_and_pins_the_reviewed_cursor(tmp_path, monkeypatch):
    from avui.runtime import Event

    from tests.integration.test_swarm_recovery import make_swarm
    from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
    from wairu.sessions.swarm_retry import batch_retries, decline_retry
    from wairu.subagents import SubagentResult

    monkeypatch.chdir(tmp_path)
    swarm = await make_swarm(tmp_path)
    swarm.accept_attached_retries = True
    worker_entered, release_worker = asyncio.Event(), asyncio.Event()
    chat = swarm.dispatcher._llmcore.chat

    async def wait_on_first_worker(message, **kwargs):
        if message.split()[-1] == "beta":
            worker_entered.set()
            await release_worker.wait()
        return await chat(message, **kwargs)

    monkeypatch.setattr(swarm.dispatcher._llmcore, "chat", wait_on_first_worker)
    batch = SwarmReceipts(swarm.journal, str(tmp_path), "parent")
    _, policy = swarm.plugin.review_scope()
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": batch.parent, "description": "Recover reviews",
        "prompt_template": "Review {{item}}", "items": ["alpha", "beta", "gamma", "delta"], "policy": policy,
    })
    await batch.member_event(1, SubagentResult(ok=True, summary="Saved alpha"))
    await batch.member_event(2, None)
    holding, release = asyncio.Event(), asyncio.Event()

    class Parent(ReviewSession):
        session_id = "conversation"
        llmcore_session_id = batch.parent
        active_engine = "lite"
        _swarm = swarm

        async def _chat(self, prompt):
            holding.set()
            await release.wait()

    backend = HeadlessBackend(HeadlessConfig(Size(80, 24)))
    host = WairuAvui(Parent(), backend)
    run = asyncio.create_task(host.run())
    worker = f"{batch.id}/2"
    other = f"{batch.id}/3"

    def input_event(value, *, kind="key.pressed"):
        payload = {"text" if kind == "text" else "key": value}
        host.surface.tree.router.dispatch_input(Event(f"input.{kind}", source="test", payload=payload))

    def requests():
        return batch_retries(swarm.journal, str(tmp_path), batch.id)

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text("Wait here")
        assert host.composer.submit()
        await asyncio.wait_for(holding.wait(), 4)
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text("/tasks")
        assert host.composer.submit()
        await wait_for(lambda: "Recover reviews" in backend.plain_text())
        view = host.task_browser
        input_event("Enter")
        await wait_for(lambda: worker in view.retry_targets and "t retry" in backend.plain_text())
        input_event("Down")
        input_event("Down")
        assert view.selection.cursor_key == worker
        input_event("Up")
        input_event(" ", kind="text")
        assert not view.retry_marks
        input_event("Down")
        input_event(" ", kind="text")
        input_event("Down")
        assert view.selection.cursor_key == other
        input_event("Space")
        assert list(view.retry_marks) == [worker, other]
        input_event("Space")
        assert list(view.retry_marks) == [worker]
        input_event("Space")
        await wait_for(lambda: "2 marked" in backend.plain_text())
        input_event("t", kind="text")
        assert view.retry_review is not None, backend.plain_text()
        await wait_for(lambda: "can incur another charge" in backend.plain_text())
        reviewed = view.retry_review
        assert [(target.ordinal, target.generation, target.unknown) for target in reviewed] == [
            (2, 1, True), (3, 1, False),
        ]
        input_event("Esc")
        assert view.retry_review is None and not requests()

        input_event("t", kind="text")
        assert view.retry_review == reviewed
        await batch.member_event(4, SubagentResult(ok=True, summary="Saved delta"))
        await batch.record("close", "batch.closed", {"state": "partial"})
        input_event("Enter")
        await wait_for(lambda: "Stale swarm cursor" in backend.plain_text())
        assert not requests()

        input_event("r", kind="text")
        await wait_for(lambda: view.retry_targets[worker].cursor > reviewed[0].cursor and view.operation.done())
        input_event("t", kind="text")
        await wait_for(lambda: "Review and mark the workers again" in backend.plain_text())
        assert not view.retry_marks and not requests()
        input_event("Up")
        input_event("Space")
        input_event("Down")
        input_event("Space")
        input_event("t", kind="text")
        input_event("Enter")
        await wait_for(lambda: "Retry queued for workers 2, 3" in backend.plain_text(), timeout=20)
        [receipt] = requests()
        assert receipt["members"] == [2, 3] and receipt["retry_unknown"] and receipt["state"] == "queued"
        assert receipt["reviewed_at"] > reviewed[0].cursor
        assert not view.retry_marks
        assert not (tmp_path / "invocations").exists()
        await asyncio.to_thread(decline_retry, swarm.journal, receipt, "Original route grant required")
        await wait_for(lambda: worker in view.retry_targets and view.operation.done())
        input_event("Up")
        assert view.selection.cursor_key == worker
        input_event("Space")
        input_event("Down")
        input_event("Space")
        input_event("t", kind="text")
        input_event("Enter")
        await wait_for(lambda: len(requests()) == 2)
        queued, declined = requests()
        assert queued["id"] != declined["id"] == receipt["id"]
        assert queued["state"] == "queued" and declined["state"] == "declined"
        release.set()
        await asyncio.wait_for(worker_entered.wait(), 4)
        await wait_for(lambda: "Retry generation 2 progress · 0/2 completed · 1 queued · 1 running"
                       in view.nodes[batch.id]["detail"])
        receipt, _ = requests()
        assert receipt["state"] == "admitted" and receipt["admitted_generation"] == 2
        release_worker.set()
        # Both workers have to publish durable results before the next poll.
        await wait_for(lambda: "Retry generation 2 progress · 2/2 completed" in view.nodes[batch.id]["detail"],
                       timeout=20)
        roster = read_swarm(swarm.journal, str(tmp_path), batch.id)
        assert [m["result"]["summary"] for m in roster["members"]] == [
            "Saved alpha", "reviewed beta", "reviewed gamma", "Saved delta",
        ]
        assert sorted((tmp_path / "invocations").read_text().splitlines()) == ["beta", "gamma"]
    finally:
        release.set()
        release_worker.set()
        host.app.stop(reason="test complete")
        await run


async def test_background_notices_preserve_stream_and_pending_approval(monkeypatch):
    from avui.runtime import Event

    async def run_tower(args, config, notify):
        for index in range(70):
            notify(f"Tower member update {index}")
        return "Final Tower report"

    monkeypatch.setattr("wairu.tui.avui_app.run_tower", run_tower)
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    session = ReviewSession()
    session.config_path = None
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    approval = None
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text("A draft")
        host.token("Part one. ")
        block = host.streaming_block
        assert await host.notices.job_completed({
            "state": "exited", "returncode": 0, "id": "c" * 32, "label": "private command arguments",
        })
        host._tower_report("Tower progress while streaming")
        host.token("Part two.")
        assert host.model.block(block).content == "Part one. Part two."
        assert host.composer.value == "A draft"
        assert host.surface.tree.focused_widget is host.composer
        await wait_for(lambda: "Job exited" in backend.plain_text())

        approval = asyncio.create_task(host.approve(SimpleNamespace(name="patch_file"), {"path": "private.py"}))
        await wait_for(lambda: host.pending is not None)
        future = host.pending
        status = host.status.text
        assert await host.notices.job_completed({
            "state": "exited", "returncode": 1, "id": "e" * 32, "swarm_batch": "f" * 32,
            "label": "private review arguments",
        })
        assert await host.notices.job_completed({
            "state": "exited", "returncode": -9, "id": "a" * 32, "swarm_batch": "b" * 32,
            "label": "private interrupted review arguments",
        })
        assert await host.notices.review_completed({"batch_id": "d" * 32, "member": 2,
                                                    "generation": 3, "state": "completed"})
        await host._run_tower("run test")
        assert host.status.text == status
        assert host.pending is future and not future.done()
        assert host.surface.tree.focused_widget is host.composer
        assert host.composer.value == "A draft"
        assert "Tower member update" not in host.model.blocks[-1].content
        history = host.notices.history_text()
        assert "/jobs read " + "c" * 32 in history
        assert f"Swarm review job incomplete · /swarm status {'f' * 32}" in history
        assert f"Swarm review job interrupted · /tasks · {'b' * 32}" in history
        assert f"/swarm result {'d' * 32} 2 --generation 3" in history
        assert "Approval waiting" in history
        assert "Tower report ready" in history and history.count("Tower progress ·") == 1
        assert "private" not in history

        host.composer.set_text("/notices")
        assert host.composer.submit()
        await wait_for(lambda: "Notification history" in backend.plain_text())
        host.surface.tree.router.dispatch_input(Event("input.key.pressed", source="test", payload={"key": "Esc"}))
        await wait_for(lambda: host.surface.tree.focused_widget is host.composer)
        assert not future.done()
        host.composer.set_text("/deny 1")
        assert host.composer.submit()
        assert await approval is False
        assert any(row.content == "7 earlier Tower updates · /tower batches" for row in host.model.blocks)
        assert host.model.blocks[-2].content == "Tower member update 69"
        assert host.model.blocks[-1].content == "Final Tower report"
    finally:
        host.app.stop(reason="test complete")
        await run
        if approval is not None:
            await approval


async def test_attached_history_notifies_only_outstanding_approvals():
    from wairu.tui.turn_observer import TurnObserver

    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    observer = TurnObserver("unused", "workspace", "turn", conversation=True, backend=backend)
    run = asyncio.create_task(observer.app.run_until_stopped())
    base = {"at": "2025-01-01T00:00:00Z", "turn_id": "turn"}
    try:
        await wait_for(lambda: observer.notices.mounted)
        observer._record({**base, "kind": "approval.requested", "seq": 1, "position": 7,
                          "request_id": "old", "tool": "private_old_tool"})
        observer._record({**base, "kind": "approval.decided", "seq": 2, "position": 8,
                          "request_id": "old", "approved": False})
        observer._record({**base, "kind": "approval.requested", "seq": 3, "position": 9,
                          "request_id": "open", "tool": "private_current_tool"})
        observer._sync_approval_notices()
        observer._sync_approval_notices()
        await wait_for(lambda: "Approval waiting" in backend.plain_text())
        history = observer.notices.history_text()
        assert history.count("/review 9") == 1
        assert "/review 7" not in history and "private" not in history
        assert observer.surface.tree.focused_widget is observer.composer
        observer._record({**base, "kind": "approval.decided", "seq": 4, "position": 10,
                          "request_id": "open", "approved": True})
        observer._sync_approval_notices()
        assert "[acknowledged]" in observer.notices.history_text()
    finally:
        observer.app.stop(reason="test complete")
        await run


async def test_attached_action_uses_its_own_connection_and_preserves_a_lost_goal_receipt(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager

    from wairu.host.client import HostConnectionError
    from wairu.tui import turn_observer

    backend = HeadlessBackend(HeadlessConfig(Size(90, 24)))
    observer = turn_observer.TurnObserver("workspace.sock", str(tmp_path), "anchor", conversation=True, backend=backend)
    capabilities = ["goal.verified.run.submit"]
    submitted = []
    closed = []

    async def unusable(*args, **kwargs):
        raise HostConnectionError("Open a new host connection")

    watch = SimpleNamespace(hello={"capabilities": capabilities}, submit_verified_goal_run=unusable)
    observer.client = watch

    async def submit(turn_id, command_id, *, at, **options):
        assert turn_id == "anchor" and at == 3
        submitted.append((command_id, options))
        if len(submitted) == 1:
            raise HostConnectionError("The reply was lost after admission")
        return {"command_id": command_id, "goal_id": "goal", "at": at, "state": "queued"}

    @asynccontextmanager
    async def control(endpoint, *, workspace, request_timeout):
        assert str(endpoint) == "workspace.sock" and workspace == str(tmp_path)
        try:
            yield SimpleNamespace(hello={"capabilities": capabilities}, submit_verified_goal_run=submit)
        finally:
            closed.append(True)

    monkeypatch.setattr(turn_observer, "attach_host", control)
    results = []

    def done(ok, message):
        results.append((ok, message))

    await observer._command("/goal run 3", done)
    assert results == [(False, "The reply was lost after admission")]
    assert len(submitted) == 1 and len(closed) == 1
    assert observer.client is watch and observer.unconfirmed_goal_run[2] == submitted[0][0]

    await observer._command("/goal run 3", done)
    assert results[-1] == (True, "")
    assert submitted == [submitted[0], submitted[0]] and len(closed) == 2
    assert observer.client is watch and observer.unconfirmed_goal_run is None
    assert observer.goal_run_watch == submitted[0][0]
    assert "Goal run queued" in observer.model.blocks[-1].content


async def test_background_question_notices_follow_new_offers_while_a_view_is_open():
    from avui.widget import WidgetConfig
    from avui.widgets import TextView

    class QuestionSession(ReviewSession):
        accepts_background_replies = True
        boundary = 1

        def background_question_store(self):
            return self

        def page(self, *, after=0, through=None, limit):
            boundary = self.boundary if through is None else through
            return {"through": boundary, "questions": [{"question_id": str(after + 1)}] if boundary > after else []}

    session = QuestionSession()
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    message = "Background question available"
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        await wait_for(lambda: host.notices.history_text().count(message) == 1)
        host.composer.set_text("Draft before opening a view")
        view = TextView(WidgetConfig("test-view", focusable=True))
        host._mount_view(view, view)
        session.boundary = 2  # A second question opens behind the same first offer.
        await wait_for(lambda: host.notices.history_text().count(message) == 2)
        await wait_for(lambda: message in backend.plain_text())
        assert host.surface.tree.focused_widget is view
        assert host.composer.value == "Draft before opening a view"
        host._unmount_view(view)
        assert host.surface.tree.focused_widget is host.composer
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_side_question_toggle_and_cancel_preserve_the_main_draft_and_approval(monkeypatch):
    from avui.runtime import EventEmitter, VirtualClock

    from wairu.repl import side_chat

    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def ask(question, *, on_token, on_tool_activity):
        assert question == "Check the earlier answer"
        on_token("Side draft")
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(side_chat, "SideConversation", lambda _: SimpleNamespace(ask=ask, tool_rounds=3))
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    session = ReviewSession()
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())

    async def submit(composer, command):
        await wait_for(lambda: composer.tree is not None and not composer.submission_pending)
        composer.set_text(command)
        assert composer.submit()

    try:
        await wait_for(lambda: getattr(session, "ui", None) is host)
        await submit(host.composer, "file.py")
        await wait_for(lambda: host.pending is not None)
        approval, turn = host.pending, host.turn
        await submit(host.composer, "/btw Check the earlier answer")
        await asyncio.wait_for(entered.wait(), 4)
        side = host.side_chat
        await wait_for(lambda: "Side conversation" in backend.plain_text())
        assert "Main chat needs approval" in side.attention.text
        side.composer.set_text("Unsent side draft")
        emitter = EventEmitter(lambda: 1, VirtualClock(), "side-chat-test")
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Escape", "repeat": False}))
        await wait_for(lambda: host.side_chat is None)
        assert not side.task.done() and host.pending is approval and not approval.done()
        host.composer.set_text("Unsent main draft")
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Alt+B", "repeat": False}))
        await wait_for(lambda: host.side_chat is side)
        assert host.composer.value == "Unsent main draft"
        assert side.composer.value == "Unsent side draft"
        assert host.surface.tree.focused_widget is side.composer
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Ctrl+C", "repeat": False}))
        await asyncio.wait_for(cancelled.wait(), 4)
        assert side.task.cancelled() and host.turn is turn and not turn.done()
        assert host.pending is approval and not approval.done()
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Escape", "repeat": False}))
        await wait_for(lambda: host.side_chat is None)
        assert host.composer.value == "Unsent main draft"
        await submit(host.composer, "/allow 1")
        await wait_for(turn.done)
        assert not any("Side draft" in row.content or "earlier answer" in row.content for row in host.model.blocks)
        assert any(row.content == "Approved." for row in host.model.blocks)
        session.llmcore_session_id = "different-conversation"
        host.conversation_rebound()
        await submit(host.composer, "/btw")
        await wait_for(lambda: host.side_chat is not None)
        await wait_for(lambda: "Enter a side question" in backend.plain_text())
        assert host.side_chat is not side and not host.side_chat.model.blocks
        await submit(host.side_chat.composer, "/close")
        await wait_for(lambda: host.side_chat is None)
        assert host._side_chat_session is None

        entered.clear()
        cancelled.clear()
        await submit(host.composer, "/side Check the earlier answer")
        await asyncio.wait_for(entered.wait(), 4)
        side = host.side_chat
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Escape", "repeat": False}))
        await wait_for(lambda: host.side_chat is None)
        await submit(host.composer, "/quit")
        await asyncio.wait_for(run, 4)
        assert cancelled.is_set() and side.task.cancelled()
    finally:
        if not run.done():
            host.app.stop(reason="test complete")
        await run


def test_live_request_rows_show_only_the_current_prepared_comparison():
    from wairu.tui.avui_app import _ModelRequest

    request = _ModelRequest(1, 9, 0)
    progress = {"observed_routes": 1, "routes": [{
        "instance": "fixture", "model": "model", "outcome": "unconfirmed", "prepared_context": {"messages": 7},
    }]}
    request.observe({**progress, "context_change": {"from_request": 3, "state": "compared",
        "count_delta": {"messages": 3, "estimated_input_tokens": 444}, "source_count_delta": {"tool_exchange": 2}}})
    rows = dict(request.rows())
    assert rows["Prepared input"] == "7 messages"
    assert rows["Prepared input change"] == "vs request #3 · +3 messages · +444 estimated input tokens · +2 native tool exchange"
    request.observe(progress)
    assert "Prepared input change" not in dict(request.rows())


async def test_live_statistics_leave_the_active_stream_and_task_intact(tmp_path, monkeypatch):
    from avui.runtime import EventEmitter, VirtualClock

    from wairu.sessions import swarm_usage
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.sessions.usage import UsageRoute, UsageTally
    from wairu.subagents import SubagentResult

    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr(swarm_usage, "default_journal", lambda: journal)
    batch = SwarmReceipts(journal, str(tmp_path), "owner")
    await batch.record("admit", "batch.opened", {
        "version": 1, "description": "Legacy review", "items": ["one", "two"], "session_id": "owner",
    })
    await batch.member_event(1, None)
    await batch.member_event(1, SubagentResult(ok=True, input_tokens=14, output_tokens=7))
    await batch.member_event(2, None)
    await batch.member_event(2, SubagentResult(ok=False, cancelled=True, unmetered_calls=1))
    await batch.record("close", "batch.closed", {"state": "partial"})

    tally = UsageTally()
    tally.begin_turn()
    tally.record_call(600, 30)
    session = ReviewSession()
    session.active_engine = "lite"
    session.get_session_info = lambda: {"session_id": "owner", "provider": "fixture", "model": "text"}

    async def get_balance():
        return {"is_available": True, "balance_infos": [{"currency": "USD", "total_balance": "14.00"}]}

    provider_config = {"providers": {"fixture": {"type": "deepseek", "api_key": "probe-fixture"}}}
    session._llmcore = SimpleNamespace(
        config=provider_config,
        get_available_providers=lambda: ["fixture"],
        get_provider=lambda name: SimpleNamespace(get_balance=get_balance),
    )
    monkeypatch.setattr("wairu.credentials._load_provider_config", lambda *_args, **_options: provider_config)

    async def list_models(name, settings, *, session_keys):
        assert name == "fixture"
        return {"text": None}, {}

    monkeypatch.setattr("wairu.repl.provider_check._fetch", list_models)
    session._tool_dispatcher = SimpleNamespace(
        usage_tally=tally, session_id="owner", inspect_tool_catalog=lambda: ([{
            "name": "read_file_lines", "source": "files", "exposure": "persona blocked",
            "risk": "low", "approval": "no per-call prompt", "permissions": ("read_fs",),
            "rune": None, "execution_target": None, "description": "Read numbered lines.",
        }], []),
    )
    first_read, prepare, settle = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def chat(_):
        async def tool(release, name, arguments):
            session.ui.tool_activity(name, arguments, "start")
            await release.wait()
            session.ui.tool_activity(name, arguments, "success")

        async with asyncio.TaskGroup() as readers:
            readers.create_task(tool(first_read, "read_file_lines", {"path": "first.txt"}))
            readers.create_task(tool(prepare, "mcp__fetch", {}))
        tally.begin_turn()
        tally.record_call(12, 3, route=UsageRoute("deepseek", "text", "served"))
        session.ui.token("Alpha ")
        await settle.wait()
        session.ui.token("beta")
        session.ui.assistant_message("Alpha beta")

    session._chat = chat
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())

    async def inspect(command, marker):
        await wait_for(lambda: not host.composer.submission_pending)
        previous = host._stream_report
        host.composer.set_text(command)
        assert host.composer.submit()
        await wait_for(lambda: host._stream_report is not None and host._stream_report is not previous)
        text = host.inline_view.buffer.text
        assert marker in text, text
        await wait_for(lambda: "Esc hides" in backend.plain_text())
        return text

    try:
        await wait_for(lambda: getattr(session, "ui", None) is host)
        host.composer.set_text("Begin streaming")
        assert host.composer.submit()
        turn = host.turn
        await wait_for(lambda: host.live_activity.text == "Running 2 tools · read_file_lines")
        report = await inspect("/usage last", "No settled Lite usage observed yet")
        assert "600" not in report
        await inspect("/status", "Activity · Running 2 tools · read_file_lines")
        report_before_exit = host._stream_report
        first_read.set()
        await wait_for(lambda: host.live_activity.text == "Running mcp__fetch")
        host.tool_activity("mcp__fetch", {"progress": 2.0, "total": 5.0}, "progress")
        await wait_for(lambda: host.live_activity.text == "Running mcp__fetch · MCP progress 2/5")
        assert all("MCP progress" not in block.content for block in host.model.blocks)
        assert host._stream_report is report_before_exit
        prepare.set()
        await wait_for(lambda: host.streaming_block is not None)
        await wait_for(lambda: host.live_activity.text == "Receiving a response")
        assert host._stream_report is report_before_exit
        block = host.streaming_block
        await inspect("/status", "Activity · Receiving a response")
        emitter = EventEmitter(lambda: 1, VirtualClock(), "statistics-test")
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Escape", "repeat": False}))
        await wait_for(lambda: host._stream_report is None)
        await inspect("/usage last", "Current turn · served:text")
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Escape", "repeat": False}))
        await wait_for(lambda: host._stream_report is None)
        await inspect("/usage account", "Available balance · USD · 14.00")
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Escape", "repeat": False}))
        await wait_for(lambda: host._stream_report is None)
        await inspect("/provider check", "Model · text · listed")
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Escape", "repeat": False}))
        await wait_for(lambda: host._stream_report is None)
        await inspect("/tools explain read_file_lines", "Catalog · persona blocked")
        assert host.streaming_block == block and host.model.block(block).content == "Alpha "
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Escape", "repeat": False}))
        await wait_for(lambda: host._stream_report is None)
        await inspect("/compact --preview", "Compaction queued for the end of this turn.")
        await inspect("/compact cancel", "Queued compaction cancelled.")
        await inspect("/swarm status", "Local swarm unavailable.")
        await inspect(f"/swarm usage {batch.id} --attempts", "tokens from 1/2 entries")
        await inspect(f"/usage swarm {batch.id}", "Route · Unavailable")
        await inspect("/usage invalid-scope", "Use /usage [session|run|last|recorded|history|workspace|darwin]")
        saved_report = host._stream_report
        assert host.turn is turn and not turn.done()
        assert host.streaming_block == block and host.model.block(block).content == "Alpha "
        settle.set()
        await wait_for(turn.done)
        await wait_for(lambda: not host.live_activity.text)
        assert host.model.block(block).content == "Alpha beta"
        assert sum(row.content == "Alpha beta" for row in host.model.blocks) == 1
        assert host._stream_report is None
        [reported] = [row for row in host.model.blocks if row.content == saved_report.transcript]
        assert reported.status == saved_report.status
    finally:
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("cancel", [False, True], ids=["finish", "cancel"])
async def test_delayed_statistics_for_a_finished_turn_leave_the_next_stream_alone(monkeypatch, cancel):
    inspecting = asyncio.Event()
    finish_inspection = asyncio.Event()
    finish = {prompt: asyncio.Event() for prompt in ("First", "Second")}

    class Session(ReviewSession):
        async def _chat(self, prompt):
            self.ui.token(f"{prompt} ")
            await finish[prompt].wait()
            self.ui.token("done")
            self.ui.assistant_message(f"{prompt} done")

    async def delayed_status(session, args, *, activity):
        assert activity.label == "Receiving a response"
        inspecting.set()
        await finish_inspection.wait()
        return [("First turn", "Saved status")]

    monkeypatch.setattr("wairu.tui.avui_app.status_rows", delayed_status)
    backend = HeadlessBackend(HeadlessConfig(Size(98, 25)))
    host = WairuAvui(Session(), backend)
    run = asyncio.create_task(host.run())

    async def submit(text):
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text(text)
        assert host.composer.submit()

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        await submit("First")
        await wait_for(lambda: host.streaming_block is not None)
        first_turn = host.turn
        await submit("/status")
        await wait_for(inspecting.is_set)
        finish["First"].set()
        await wait_for(first_turn.done)

        await submit("Second")
        await wait_for(lambda: host.turn is not first_turn and host.streaming_block is not None)
        second_block = host.streaming_block
        finish_inspection.set()
        await wait_for(host.inspection.done)

        assert host._stream_report is None
        assert host.streaming_block == second_block and host.model.block(second_block).content == "Second "
        assert all("First turn · Saved status" not in row.content for row in host.model.blocks)
        if cancel:
            host.turn.cancel()
        else:
            finish["Second"].set()
        await wait_for(host.turn.done)
        response = host.model.block(second_block)
        assert response.content == ("Second " if cancel else "Second done")
        assert response.status.value == ("CANCELLED" if cancel else "COMPLETE")
        [report] = [row for row in host.model.blocks if "First turn · Saved status" in row.content]
        assert report.id > second_block
    finally:
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("ending", ["cancel-queue", "cancel-turn", "cancel-before-start", "failed"])
async def test_avui_discards_queued_compaction_when_cancelled_or_turn_fails(ending):
    from unittest.mock import AsyncMock

    from wairu.sessions.coding_handoff import CompactionAnchor

    entered, release = asyncio.Event(), asyncio.Event()
    session = ReviewSession()
    session.active_engine = "lite"
    session.compaction_anchor = AsyncMock(return_value=CompactionAnchor("workspace", "owner", "owner", 0))
    session.compact_history = AsyncMock()

    async def chat(prompt):
        entered.set()
        await release.wait()
        return ending != "failed"

    session._chat = chat
    host = WairuAvui(session, HeadlessBackend(HeadlessConfig(Size(95, 24))))
    run = asyncio.create_task(host.run())

    def submit(command):
        result = []
        host.submit(command, lambda accepted, message: result.append((accepted, message)))
        [answer] = result
        return answer

    try:
        await wait_for(lambda: getattr(session, "ui", None) is host)
        assert submit("Check the evidence.") == (True, "")
        if ending != "cancel-before-start":
            await asyncio.wait_for(entered.wait(), 4)
        accepted, message = submit(f"/compact --commit {'1' * 64}")
        assert not accepted and "active turn settles" in message
        assert submit("/compact --preview") == (True, "")
        accepted, message = submit("/compact")
        assert not accepted and "already queued" in message
        if ending == "cancel-queue":
            assert submit("/compact cancel") == (True, "")
            assert not host.turn.done()
        elif ending.startswith("cancel-"):
            assert submit("/cancel") == (True, "")
        release.set()
        await wait_for(lambda: host.turn.done())
        assert host._foreground_chat is None
        assert entered.is_set() is (ending != "cancel-before-start")
        session.compact_history.assert_not_awaited()
        expected = {
            "cancel-queue": "Queued compaction cancelled.",
            "cancel-turn": "Queued compaction cancelled with the turn.",
            "cancel-before-start": "Queued compaction cancelled with the turn.",
            "failed": "Skipped queued compaction. No settled Lite conversation was available.",
        }
        assert expected[ending] in [b.content for b in host.model.blocks]
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_avui_composer_lists_and_reads_scoped_background_jobs(tmp_path, monkeypatch):
    import os
    import sys

    from wairu.repl.commands import REPLCommandHandler
    from wairu.sessions import code_index_job
    from wairu.sessions.journal import default_journal
    from wairu.sessions.process_jobs import ProcessJobs

    if os.name != "posix":
        pytest.skip("Requires POSIX process groups")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    session = ReviewSession()
    session.session_id = "owner"
    session.config_path = None
    session._command_handler = REPLCommandHandler(session)
    jobs = ProcessJobs(default_journal(), tmp_path, session.session_id)
    (tmp_path / ".git").mkdir()
    package = tmp_path / "test package"
    package.mkdir()
    started = []

    def start(request, *, owner):
        assert (request.target, owner) == (str(package), "owner")
        job = jobs.start([sys.executable, "-c", "print('\x1b[2Jbuild output')"], label="Test build")
        started.append(job["job_id"])
        return job

    monkeypatch.setattr(code_index_job, "start_index_job", start)
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text('/index "test package"')
        assert host.composer.submit()
        await wait_for(lambda: "Code index job" in backend.plain_text() and not host.composer.submission_pending)
        (target,) = started
        host.composer.set_text("/jobs")
        assert host.composer.submit()
        await wait_for(lambda: "Test build" in backend.plain_text() and not host.composer.submission_pending)
        async with asyncio.timeout(12):
            while (await asyncio.to_thread(jobs.inspect, target))["state"] != "exited":
                await asyncio.sleep(0.05)
        host.composer.set_text(f"/jobs read {target}")
        assert host.composer.submit()
        await wait_for(lambda: "build output" in backend.plain_text())
        result = next(row.content for row in host.model.blocks if "build output" in row.content)
        assert "exit 0" in result and "\x1b" not in result
    finally:
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("portable", [False, True])
async def test_trace_opens_from_the_avui_composer_during_an_approval(tmp_path, portable):
    from tests.unit.test_trace import write_provider_trace
    from wairu.sessions.trace_export import export_shareable_trace

    path = tmp_path / "provider trace.jsonl"
    write_provider_trace(path)
    if portable:
        shareable = tmp_path / "shareable trace.jsonl"
        export_shareable_trace(path, shareable)
        path.unlink()
        path = shareable
    session = ReviewSession()
    host = WairuAvui(session, HeadlessBackend(HeadlessConfig(Size(98, 24))))
    run = asyncio.create_task(host.run())

    async def submit(text):
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text(text)
        assert host.composer.submit()

    try:
        await wait_for(lambda: getattr(session, "ui", None) is host)
        await submit("parser.py")
        await wait_for(lambda: host.pending is not None)
        await submit(f'/trace "{path}"')
        await wait_for(lambda: any("HTTP 429" in block.content for block in host.model.blocks))
        detail = next(block.content for block in host.model.blocks if "HTTP 429" in block.content)
        if portable:
            assert "Shareable trace" in detail and "request 1 · route 1" in detail
            assert "review-seat" not in detail and "fallback-seat" not in detail
        else:
            assert "review-seat/review" in detail and "fallback-seat/review" in detail
        assert "unconfirmed" in detail and "1 missing provider observations" in detail
        assert not host.pending.done()
        await submit("/deny 1")
        await wait_for(lambda: any("Denied." in block.content for block in host.model.blocks))
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_tool_audit_during_stream_keeps_the_last_assistant_block(tmp_path):
    from tests.unit.test_trace_context import write_context_trace

    path = tmp_path / "tool trace.jsonl"
    write_context_trace(path)
    backend = HeadlessBackend(HeadlessConfig(Size(98, 24)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.token("Before the audit. ")
        block = host.streaming_block
        host.composer.set_text(f'/trace tools "{path}" 2')
        assert host.composer.submit()
        await wait_for(lambda: "Declaration changed" in backend.plain_text())
        host.token("After the audit.")
        assert host.model.block(block).content == "Before the audit. After the audit."
        host.assistant_message("Before the audit. After the audit.")
        assert "Declaration changed" in host.model.blocks[-1].content
        assert host.surface.tree.focused_widget is host.composer
    finally:
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize(("subcommand", "expected"), [
    ('"provider trace.jsonl"', "HTTP 429"),
    ('diff "provider trace.jsonl" 1 2', "schema changed"),
    ('tools "provider trace.jsonl" 2', "Declaration changed"),
    ('explain "provider trace.jsonl" 1', "Tool lookup failed"),
    ('diff "preparation trace.jsonl" 1 2', "Omitted by history budget"),
    ('diff "preparation trace.jsonl" 1 2 --against "second trace.jsonl"', "content and schema equality unavailable"),
    ('"exported trace.jsonl"', "Shareable trace"),
])
def test_real_terminal_inspects_a_provider_trace(tmp_path, subcommand, expected):
    import os
    import sys

    from tests.unit.test_trace import write_provider_trace
    from tests.unit.test_trace_context import write_context_trace
    from wairu.sessions.trace_export import export_shareable_trace

    path = tmp_path / "provider trace.jsonl"
    if "preparation trace" in subcommand:
        write_context_trace(tmp_path / "preparation trace.jsonl", preparation=True)
        if "--against" in subcommand:
            write_context_trace(tmp_path / "second trace.jsonl", preparation=True, run="e" * 32)
    elif subcommand.startswith(("diff ", "tools ")):
        write_context_trace(path)
    elif subcommand.startswith("explain "):
        from wairu.sessions.trace import TraceRecorder

        recorder = TraceRecorder(path)
        with recorder.attempt(0, 0, 0):
            call = recorder.propose("fixture_unknown_tool", catalog="not_resolved")
            recorder.tool_event("call.unknown", call)
        recorder.close(0)
    else:
        write_provider_trace(path)
    if "exported trace" in subcommand:
        export_shareable_trace(path, tmp_path / "exported trace.jsonl")
        path.unlink()
    program = """import asyncio
from wairu.tui.avui_app import WairuAvui

class Session:
    def get_transcript(self):
        return []

    def attach_ui(self, ui):
        self.ui = ui

asyncio.run(WairuAvui(Session()).run())
"""
    run_terminal_case(
        [sys.executable, "-c", program], {**os.environ, "TERM": "xterm-256color"},
        [(b"Enter sends", f"/trace {subcommand}".encode()), (expected.encode(), b"/quit")],
        cwd=tmp_path, dimensions=(26, 92),
    )


def write_browser_trace(path, journal):
    from tests.unit.test_trace_context import write_context_trace

    workspace, turn = str(path.parent), "c" * 32
    common = {"stream": turn, "workspace": workspace, "parent": "original-session", "category": "coding"}
    journal.append(**common, expected_tail=0, command="open", kind="turn.opened",
                   body={"version": 2, "parent_session": common["parent"]})
    journal.append(**common, expected_tail=1, command="saved-edit", kind="tool.result", body={
        "step": 1, "executed": True, "pending": None,
        "result": {"tool_name": "patch_file", "call_id": "private-wire-id", "success": True,
                   "recovery": "post_image_observed", "result": {"path": "private-file.txt"}},
    })
    journal.append(**common, expected_tail=2, command="later-approval", kind="approval.requested", body={
        "step": 2, "call_id": "private-approval-id",
    })
    verifier = {"step": 2, "call_id": "private-verifier-id"}
    journal.append(**common, expected_tail=3, command="proposal", kind="attempt.settled", body={
        "step": 2, "calls": [{"id": verifier["call_id"], "name": "run_command"}],
    })
    journal.append(**common, expected_tail=4, command="approved", kind="approval.decided",
                   body={**verifier, "approved": True})
    journal.append(**common, expected_tail=5, command="started", kind="effect.started", body=verifier)
    journal.append(**common, expected_tail=6, command="exited", kind="tool.result", body={
        "step": 2, "executed": True, "pending": None, "shell_completion": 6,
        "result": {"tool_name": "run_command", "call_id": verifier["call_id"], "success": True,
                   "result": {"returncode": 7, "stdout": "private-verifier-output", "timed_out": False}},
    })
    write_context_trace(path)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["turn"] = turn
    for row, name, model in zip(records[1:3], ("primary", "fallback"), ("reviewer", "verifier"), strict=True):
        row.update(configured_instance=name, model=model)
    for linked in (
        {"kind": "effect.reconciled", "journal_seq": 2},
        {"kind": "effect.failed", "journal_seq": 7, "step": 2, "call": 3, "attempt": 2,
         "tool": "run_command", "proposal_sequence": 4, "approval_sequence": 5, "effect_sequence": 6},
        {"kind": "effect.reconciled", "journal_seq": 9},
        {"kind": "effect.reconciled", "journal_seq": 3},
    ):
        records.insert(-1, {"schema": records[0]["schema"], "run": records[0]["run"], **linked})
    path.write_text("".join(json.dumps({**row, "seq": number}) + "\n" for number, row in enumerate(records, 1)))


@pytest.mark.parametrize("in_scope", [True, False])
def test_real_terminal_browses_trace_and_returns_to_same_approval(tmp_path, in_scope):
    import os
    import sys

    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "original"
    workspace.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    home = tmp_path / "home"
    journal = SessionJournal(home / ".local/share/wairu/journal")
    path = workspace / "provider trace.jsonl"
    write_browser_trace(path, journal)
    trace_bytes = path.read_bytes()
    program = """import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

asyncio.run(WairuAvui(ReviewSession()).run())
"""
    down = b"\x1b[B"
    actions = [
        (b"Enter sends", b"parser.py\r"),
        (b"/allow 1", f'/trace browse "{path}"\r'.encode()),
        (b"Space pin base", b" "),
        (b"Base attempt 1", down + b"\r"),
        (b"schema changed", down + b"\r"),
    ]
    if in_scope:
        actions.extend([
            (b"Approved post-image observed", down + b"\r"),
            (b"Shell exit code 7", down + b"\r"),
            (b"Effect receipt #9 unavailable", b"\t\x1b"),
        ])
    else:
        actions.append((b"Effect receipt #2 unavailable", b"\x1b"))
    actions.extend([(b"/allow 1", b"/deny 1\r"), (b"Denied.", b"/quit\r")])
    run_terminal_case(
        [sys.executable, "-c", program], {**os.environ, "TERM": "xterm-256color", "HOME": str(home)},
        actions, cwd=workspace if in_scope else other, dimensions=(24, 80), line_input=False,
    )
    assert path.read_bytes() == trace_bytes
    assert len(journal.events(str(workspace), "coding", "c" * 32)) == 7


@pytest.mark.parametrize("mode", ["files", "foreign", "recorded"])
def test_real_terminal_reads_cross_run_timeline_during_pending_approval(tmp_path, mode):
    import os
    import sys

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.trace import TraceRecorder
    from wairu.sessions.trace_catalog import remember_capture

    home = tmp_path / "home"
    journal = SessionJournal(home / ".local/share/wairu/journal")
    first, second = tmp_path / "first capture.jsonl", tmp_path / "replayed capture.jsonl"
    write_browser_trace(first, journal)
    turn = "c" * 32
    end = journal.append(stream=turn, workspace=str(tmp_path), parent="original-session", category="coding",
                         expected_tail=7, command="closed", kind="turn.closed", body={"answer": "private body"})
    recorder = TraceRecorder(second, turn_id=turn, provider_attempts=True)
    if mode == "recorded":
        receipts = SimpleNamespace(journal=journal, workspace=str(tmp_path), parent="original-session", id=turn)
        remember_capture(receipts, second, recorder)
    recorder.receipt("turn.replayed", end)
    recorder.close(0)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    program = """import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

ReviewSession.session_id = 'original-session'
asyncio.run(WairuAvui(ReviewSession()).run())
"""
    command = (f'/trace timeline --turn {turn} --capture "{first}"' if mode == "recorded"
               else f'/trace timeline "{first}" "{second}"')
    actions = [(b"Enter sends", b"review edit\r"), (b"/allow 1", f"{command}\r".encode())]
    if mode != "foreign":
        actions.extend([(b"Enter inspect", b"\x1b[F\x1b[A\r"), (b"Saved answer replayed", b"\t\x1b"),
                        (b"/allow 1", b"/allow 1\r")])
    else:
        actions.append((b"Unknown stream in this workspace", b"/allow 1\r"))
    actions.append((b"Approved.", b"/quit\r"))
    run_terminal_case(
        [sys.executable, "-c", program], {**os.environ, "TERM": "xterm-256color", "HOME": str(home)},
        actions, cwd=foreign if mode == "foreign" else tmp_path, dimensions=(24, 80), line_input=False,
    )


@pytest.mark.parametrize("action", ["timeline", "lineage", "watch", "history", "find", "list"])
def test_real_terminal_reads_swarm_timeline_during_pending_approval(tmp_path, action):
    import os
    import sys

    from wairu.sessions.journal import SessionJournal

    home = tmp_path / "home"
    journal = SessionJournal(home / ".local/share/wairu/journal")
    batch = "b" * 32
    journal.append(stream=batch, workspace=str(tmp_path), parent="original-session", category="swarm",
                   expected_tail=0, command="open", kind="batch.opened",
                   body={"version": 1, "items": ["private task"], "session_id": "original-session",
                         "description": "Recorded review"})
    if action == "find":
        journal.append(stream=batch, workspace=str(tmp_path), parent="original-session", category="swarm",
                       expected_tail=1, command="result", kind="member.result",
                       body={"ordinal": 1, "generation": 1, "result": {
                           "ok": True, "summary": ("Before the matched page.\n" * 75) + "Retry finding.",
                       }})
    if action == "history":
        from wairu.sessions.swarm_view import SWARM_BATCH_PAGE_SIZE

        for index in range(SWARM_BATCH_PAGE_SIZE):
            journal.append(stream=f"{index:032x}", workspace=str(tmp_path), parent="another-session", category="swarm",
                           expected_tail=0, command="open", kind="batch.opened",
                           body={"version": 1, "items": ["later task"], "session_id": "another-session",
                                 "description": f"Newer review {index + 1}"})
    program = """import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

session = ReviewSession()
session.session_id = 'original-session'
asyncio.run(WairuAvui(session).run())
"""
    selector = {
        "watch": batch, "lineage": f"{batch}/1", "find": f'"retry finding" --batch {batch}',
    }.get(action, f"{batch} --member 1")
    command = {"history": "/swarm watch", "list": "/swarm list"}.get(action, f"/swarm {action} {selector}")
    heading = b"Original assignment" if action == "lineage" else b"Roster admitted"
    actions = [
        (b"Enter sends", b"review edit\r"),
        (b"/allow 1", (command + "\r").encode()),
    ]
    if action == "history":
        actions.extend([
            ((b"Swarm history", b"Newer review"), b"\x1b[F\x1b[A\r"),
            (b"Recorded review", b"\r"),
            ((b"Read-only roster", b"Esc history"), b"\x1b"),
            ((b"Swarm history", b"Enter opens roster"), b"\x1b[B\r"),
            (b"Newer review", b"\x1b"),
        ])
    elif action == "find":
        actions.extend([
            ((b"Swarm findings", b"Retry finding.", b"Enter reads result"), b"\r"),
            ((b"page 2/2", b"Retry finding."), b"\x1b"),
            ((b"Space Mark findings", b"Esc history"), b"\x1b"),
            ((b"Swarm findings", b"Enter reads result"), b"\x1b"),
        ])
    elif action == "watch":
        actions.append((b"Read-only roster", b"\x1b"))
    elif action == "list":
        actions.extend([
            ((b"Saved swarms in this workspace", batch.encode()), f"/swarm list --before {batch}\r".encode()),
            (b"No older saved swarms", b"/allow 1\r"),
        ])
    else:
        actions.extend([(heading, b"\x1b[F\x1b[A\r"), (b"No recorded worker turn receipts", b"\x1b")])
    if action != "list":
        actions.append((b"/allow 1", b"/allow 1\r"))
    actions.append((b"Approved.", b"/quit\r"))
    run_terminal_case(
        [sys.executable, "-c", program], {**os.environ, "TERM": "xterm-256color", "HOME": str(home)},
        actions, cwd=tmp_path, dimensions=(24, 80), line_input=False,
    )
    assert len(journal.events(str(tmp_path), "swarm", batch)) == (2 if action == "find" else 1)


def test_real_terminal_compares_reports_and_returns_to_the_roster(tmp_path):
    import os
    import sys

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.subagents import SubagentResult

    home = tmp_path / "home"
    journal = SessionJournal(home / ".local/share/wairu/journal")
    batch = SwarmReceipts(journal, str(tmp_path), "provider-session")

    async def seed():
        await batch.record("open", "batch.opened", {
            "version": 1, "session_id": batch.parent, "items": ["Parser", "Storage"], "description": "Paired review",
        })
        await batch.member_event(1, SubagentResult(ok=True, summary="Parser suggests wait."))
        await batch.member_event(2, SubagentResult(ok=True, summary="Storage suggests ship."))
        await batch.record("close", "batch.closed", {"state": "completed"})

    asyncio.run(seed())
    program = """import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

session = ReviewSession()
session.session_id, session.llmcore_session_id = "conversation", "provider-session"
asyncio.run(WairuAvui(session).run())
"""
    actions = [
        (b"Enter sends", b"/tasks\r"), (b"Esc chat", b"\r"),
        (b"d compare", b"\x1b[Bd"), (b"Pinned 1@1", b"\x1b[Bd"),
        (b"Storage suggests ship.", b"\x1b"), ((b"o result", b"d compare with 1@1"), b"\x1b[Ad"),
        (b"Comparison selection cleared.", b"\x1b"),
        (b"Esc chat", b"\x1b"),
        (b"Enter sends", f"/swarm compare {batch.id} 1@1 2@1\r".encode()),
        (b"Compare swarm reports", b"\x1b"),
        (b"Enter sends", f"/swarm compare {batch.id} 1@1 2@1 --metrics\r".encode()),
        (b"Compare swarm worker metrics", b"/quit\r"),
    ]
    pty_env = {**os.environ, "TERM": "xterm-256color", "HOME": str(home)}
    run_terminal_case([sys.executable, "-c", program], pty_env, actions, cwd=tmp_path, dimensions=(24, 80), line_input=False)


@pytest.mark.parametrize("ending", ["closed", "interrupted"])
def test_real_terminal_follows_live_trace_and_keeps_cursor_pin_and_approval(tmp_path, ending):
    import os
    import subprocess
    import sys

    from wairu.sessions.journal import SessionJournal

    pytest.importorskip("fcntl")
    home = tmp_path / "home"
    seed = tmp_path / "seed.jsonl"
    path = tmp_path / "live trace.jsonl"
    journal = SessionJournal(home / ".local/share/wairu/journal")
    write_browser_trace(seed, journal)
    rows = [json.loads(line) for line in seed.read_text().splitlines()]
    third = {**rows[2], "provider_attempt": "3" * 32, "route_ordinal": 3, "observation_sequence": 3,
             "observed_ns": 3, "configured_instance": "third", "model": "reviewer"}
    seed.write_text(json.dumps([rows[1:4], [third, rows[4]]]))
    source = """import json, sys
from pathlib import Path
from wairu.sessions.trace import TraceRecorder

path, seed = map(Path, sys.argv[1:])
first, later = json.loads(seed.read_text())
recorder = TraceRecorder(path, turn_id="c" * 32, provider_attempts=True, trace_context=True)

def append(rows):
    for row in rows:
        kind = row.pop("kind")
        recorder._event(kind, **{key: value for key, value in row.items() if key not in ("run", "schema", "seq")})

append(first)
print("ready", flush=True)
if sys.stdin.readline() == "append\\n":
    append(later)
    if sys.stdin.readline() == "close\\n":
        recorder.close(0)
"""
    program = """import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

asyncio.run(WairuAvui(ReviewSession()).run())
"""
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(home)}
    with subprocess.Popen([sys.executable, "-c", source, str(path), str(seed)], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as writer:
        def append():
            writer.stdin.write(b"append\n")
            writer.stdin.flush()
            return b""

        def finish():
            if ending == "closed":
                writer.stdin.write(b"close\n")
                writer.stdin.flush()
            else:
                writer.kill()
            writer.wait(timeout=5)
            return b""

        down = b"\x1b[B"
        actions = [
            (b"Enter sends", b"pending.py\r"),
            (b"/allow 1", f'/trace follow "{path}"\r'.encode()),
            (b"fallback/verifier", b" "),
            (b"Base attempt 1", down + b"\r"),
            (b"schema changed", b"\x1b[15~"),
            (b"Context progression", append),
            (b"Attempt 3 \xc2\xb7 host call 1 \xc2\xb7 third", down + b"\r"),
            (b"schema changed", down + b"\r"),
            (b"Approved post-image observed", down + b"\r"),
            (b"Shell exit code 7", finish),
            (ending.encode(), b"\x1b[H" + down + b"\r"),
            (b"schema changed", b"\x1b"),
            (b"/allow 1", b"/allow 1\r"),
            (b"Approved.", b"/quit\r"),
        ]
        try:
            assert writer.stdout.readline() == b"ready\n"
            run_terminal_case([sys.executable, "-c", program], env, actions, cwd=tmp_path,
                              dimensions=(24, 80), line_input=False)
        finally:
            if writer.poll() is None:
                writer.kill()
                writer.wait(timeout=5)
    assert writer.returncode == (0 if ending == "closed" else -9)
    assert len(journal.events(str(tmp_path), "coding", "c" * 32)) == 7


async def test_follow_updates_the_selected_tool_call_timing(tmp_path):
    from avui.runtime import Event

    from wairu.sessions.trace import TraceRecorder

    path = tmp_path / "tool trace.jsonl"
    recorder = TraceRecorder(path)
    call = recorder.propose("run_command")
    recorder._event("approval.requested", call=call, elapsed_ns=10_000_000)
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text(f'/trace follow "{path}"')
        assert host.composer.submit()
        await wait_for(lambda: "Approval prompted" in backend.plain_text())
        browser = host.trace_browser
        assert browser.selection.cursor_key == "call:1"
        host.surface.tree.router.dispatch_input(Event("input.key.pressed", source="test", payload={"key": "F6"}))
        await wait_for(lambda: "Trace timing" in browser.details.export_text)
        assert "Approval waits · unavailable wall" in browser.details.export_text
        recorder._event("approval.granted", call=call, elapsed_ns=310_000_000)
        recorder._event("effect.started", call=call, elapsed_ns=320_000_000)
        await wait_for(lambda: "Approval waits · 300.0 ms wall" in browser.details.export_text)
        assert "Tool invocations · unavailable wall" in browser.details.export_text
        recorder._event("effect.succeeded", call=call, elapsed_ns=360_000_000)
        await wait_for(lambda: "Tool invocations · 40.0 ms wall" in browser.details.export_text)
        assert browser.selection.activate_cursor()
        await wait_for(lambda: "Invocation window · 40.0 ms" in browser.details.export_text)
        assert browser.selection.cursor_key == "call:1"
    finally:
        await recorder.aclose(0)
        host.app.stop(reason="test complete")
        await run


async def test_prompt_browser_reads_selected_exchanges_and_clears_expired_text(tmp_path, monkeypatch):
    import time

    from avui.runtime import Event

    from wairu.sessions.trace import TraceRecorder

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    path = tmp_path / "captured.jsonl"
    recorder = TraceRecorder(path, provider_attempts=True, trace_http_bodies=1)
    scope = {"attempt": 1, "provider_request": "a" * 32, "provider_attempt": "b" * 32}
    recorder._event("provider.observation", **scope, phase="adapter_entered", streaming=False,
                    provider="deepseek", model="fixture", route_ordinal=1, observation_sequence=1,
                    observed_ns=1, dropped_before=0, http_observation="enabled")
    for exchange, text in enumerate(("Original request fixture", "Second request fixture"), 1):
        data = json.dumps({"messages": [{"role": "user", "content": text}]}).encode()
        recorder._event("provider.transport", **scope, http_phase="request", http_sequence=exchange,
                        http_dropped_before=0, http_elapsed_ns=exchange, exchange=exchange,
                        byte_count=len(data), fragments=1, endpoint="chat_completions")
        binding = {"attempt_id": scope["provider_attempt"], "exchange": exchange, "direction": "request"}
        recorder._http_bodies.submit(SimpleNamespace(**binding, offset=0, data=data, outcome=None))
        recorder._http_bodies.submit(SimpleNamespace(**binding, offset=len(data), data=None, outcome="buffered"))
    await recorder.aclose(0)
    clock = [time.time()]
    monkeypatch.setattr("wairu.tui.trace_browser.time", SimpleNamespace(time=lambda: clock[0]))
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text("pending.py")
        assert host.composer.submit()
        await wait_for(lambda: "/allow 1" in backend.plain_text())
        host.composer.set_text(f'/trace browse "{path}"')
        assert host.composer.submit()
        await wait_for(lambda: "F9 request text" in backend.plain_text())
        browser = host.trace_browser

        def key(name):
            routed = host.surface.tree.router.dispatch_input(
                Event("input.key.pressed", source="test", payload={"key": name})
            )
            assert routed.handled

        key("F9")
        await wait_for(lambda: "Second request fixture" in browser.details.export_text)
        assert "exchange 2" in browser.details.export_text
        key("F9")
        await wait_for(lambda: "Original request fixture" in browser.details.export_text)
        assert "Second request fixture" not in browser.details.export_text
        clock[0] += 120
        await wait_for(lambda: "Private request text expired." in browser.details.export_text)
        key("Esc")
        await wait_for(lambda: browser.prompt_selection is None)
        key("Esc")
        await wait_for(lambda: host.trace_browser is None and "/allow 1" in backend.plain_text())
        host.composer.set_text("/allow 1")
        assert host.composer.submit()
        await wait_for(lambda: "Approved." in backend.plain_text())
        assert "Original request fixture" not in backend.plain_text()
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_follow_keeps_effect_cursor_across_pages_and_rejects_replacement(tmp_path, monkeypatch):
    from wairu.sessions.journal import SessionJournal

    path = tmp_path / "growing trace.jsonl"
    journal = SessionJournal(tmp_path / "journal")
    write_browser_trace(path, journal)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows[:4]))
    monkeypatch.setattr("wairu.tui.trace_browser._PAGE_SIZE", 3)
    monkeypatch.setattr("wairu.tui.trace_browser.default_journal", lambda: journal)
    monkeypatch.chdir(tmp_path)
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text(f'/trace follow "{path}"')
        assert host.composer.submit()
        await wait_for(lambda: "Live trace" in backend.plain_text())
        browser = host.trace_browser
        browser.selection.toggle_selection()
        browser.selection.move_cursor(2)
        assert browser.selection.cursor_key == "effect:2"
        third = {**rows[2], "seq": 5, "provider_attempt": "3" * 32, "observation_sequence": 3,
                 "observed_ns": 3, "route_ordinal": 3}
        with path.open("a") as stream:
            stream.write(json.dumps(third) + "\n")
        await wait_for(lambda: browser.page_start == 3)
        assert browser.selection.cursor_key == "effect:2"
        assert browser.base == "attempt:" + "0" * 31 + "1"
        replacement = tmp_path / "another trace.jsonl"
        write_browser_trace(replacement, SessionJournal(tmp_path / "another-journal"))
        replacement.replace(path)
        await wait_for(lambda: "source changed" in backend.plain_text())
        assert browser.follow_task.done()
        assert len(browser.attempts) == 3 and browser.selection.cursor_key == "effect:2"
        browser.selection.activate_cursor()
        await wait_for(lambda: "Approved post-image observed" in backend.plain_text())
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_browser_effect_details_follow_only_matching_receipts(tmp_path, monkeypatch):
    from wairu.sessions.journal import SessionJournal

    path = tmp_path / "provider trace.jsonl"
    journal = SessionJournal(tmp_path / "journal")
    write_browser_trace(path, journal)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.tui.trace_browser.default_journal", lambda: journal)
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text(f'/trace browse "{path}"')
        assert host.composer.submit()
        await wait_for(lambda: "Saved trace" in backend.plain_text())
        browser = host.trace_browser
        assert "F6 timing" in browser.instructions.text
        browser.selection.move_cursor(2)
        browser.selection.activate_cursor()
        await wait_for(lambda: "Approved post-image observed" in backend.plain_text())
        assert "Model step 1" in browser.details.export_text
        assert "private-" not in browser.details.export_text
        browser.selection.move_cursor(1)
        browser.selection.activate_cursor()
        await wait_for(lambda: "Shell exit code 7" in backend.plain_text())
        assert "Approval granted · journal #5" in browser.details.export_text
        assert "private-" not in browser.details.export_text
        browser.selection.move_cursor(2)
        browser.selection.activate_cursor()
        await wait_for(lambda: "Effect receipt #3 unavailable" in backend.plain_text())
        assert "private-" not in browser.details.export_text
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_browser_opens_export_without_its_source_or_journal(tmp_path, monkeypatch):
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.trace_export import export_shareable_trace

    source, export = tmp_path / "private.jsonl", tmp_path / "report.jsonl"
    write_browser_trace(source, SessionJournal(tmp_path / "fixture-journal"))
    export_shareable_trace(source, export)
    source.unlink()

    def unexpected_journal():
        pytest.fail("A portable report cannot open the private journal")

    monkeypatch.setattr("wairu.tui.trace_browser.default_journal", unexpected_journal)
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text(f'/trace browse "{export}"')
        assert host.composer.submit()
        await wait_for(lambda: "Shareable trace" in backend.plain_text())
        browser = host.trace_browser
        assert "F6 timing" not in browser.instructions.text
        browser.selection.toggle_selection()
        browser.selection.move_cursor(1)
        browser.selection.activate_cursor()
        await wait_for(lambda: "Prepared context is unavailable" in backend.plain_text())
        screen = backend.plain_text()
        assert "route 1" in screen and "route 2" in screen
        assert "primary" not in screen and "fallback" not in screen and "journal #" not in screen
    finally:
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("portable", [False, True])
async def test_browser_shows_darwin_host_stop_with_linked_activity(tmp_path, portable):
    from wairu.sessions.trace import TraceRecorder
    from wairu.sessions.trace_export import export_shareable_trace

    source, export = tmp_path / "stopped.jsonl", tmp_path / "portable.jsonl"
    capture = TraceRecorder(source, provider_attempts=True, agent_turn=True, darwin_timeline=True)
    with capture.attempt(1, 0, 0, darwin_phase="think"):
        call = capture.propose("read_file_lines")
        capture.tool_event("effect.started", call)
    capture.darwin_stop("model_attempt_limit")
    await capture.aclose(1)
    if portable:
        export_shareable_trace(source, export)

    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text(f'/trace browse "{export if portable else source}"')
        assert host.composer.submit()
        await wait_for(lambda: "Host stop · model attempt limit" in backend.plain_text())
        details = host.trace_browser.details.export_text
        assert "0 observed updates" in details
        assert "Model calls #1" in details and f"Tool calls #{call}" in details
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_inspection_reports_durable_workers_and_funds_during_a_running_turn(
    tmp_path, monkeypatch
):
    from avui.runtime import EventEmitter, VirtualClock

    SpendQuote = pytest.importorskip("llmcore.routing.reservations").SpendQuote
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.plugins.swarm import LocalSwarm
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.tool_dispatch import ToolDispatcher
    from wairu.subagents import SubagentResult

    monkeypatch.chdir(tmp_path)
    admitted = asyncio.Event()
    advance = asyncio.Event()

    class Workers(SubagentsPlugin):
        async def review_items(self, *args, observe_member, spend_guards, **kwargs):
            await observe_member(1, None)
            await spend_guards[0].admit(
                "request", SpendQuote("fixture", "review", "rev", 9, 1, 1, 1)
            )
            admitted.set()
            await advance.wait()
            await observe_member(1, SubagentResult(ok=True, summary="First worker finished."))
            await observe_member(2, None)
            await asyncio.Event().wait()

    class Session(ReviewSession):
        result = None

        async def _chat(self, prompt):
            self.result = await self._swarm.run("Review", "Check {{item}}", ["alpha", "beta"])

    backend = HeadlessBackend(HeadlessConfig(Size(110, 28)))
    session = Session()
    journal = SessionJournal(tmp_path / "journal")
    ledger = BudgetLedger(journal, str(tmp_path))
    budget_id = ledger.create(20, 1)
    files = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
    await files.initialize()
    dispatcher = ToolDispatcher(None, "parent", tools=files.get_tools())
    plugin = Workers({"max_parallel": 1})
    await plugin.initialize()
    plugin.configure_parent(dispatcher=dispatcher)
    session._swarm = LocalSwarm(dispatcher, plugin, journal=journal)
    session._swarm.set_enabled(True, budget_id=budget_id)
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())

    async def submit(draft):
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text(draft)
        assert host.composer.submit()

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        await submit("Review both")
        await wait_for(lambda: admitted.is_set() or (host.turn is not None and host.turn.done()))
        assert admitted.is_set(), (session.result, [block.content for block in host.model.blocks])
        await wait_for(lambda: "Swarm · 0/2 completed · 1 running · 1 queued" in backend.plain_text())
        assert host.composer.tree.focused_widget is host.composer
        await submit("/swarm status")
        await wait_for(lambda: "1 queued, 1 started" in backend.plain_text())
        assert "$0.00000001 available" in backend.plain_text()
        assert "$0.00000001 held" in backend.plain_text()
        assert not host.turn.done()
        draft = "Keep this follow-up draft."
        host.composer.set_text(draft)
        cursor = host.composer.cursor
        emitter = EventEmitter(lambda: 1, VirtualClock(), "owner-swarm-roster")
        backend.push_event(emitter.emit("input.key.pressed", {"key": "F2", "repeat": False}))
        await wait_for(lambda: host.swarm_roster is not None and "c Stop selected members" in backend.plain_text())
        view = host.swarm_roster
        [batch] = journal.streams(str(tmp_path), "swarm")
        assert view.batch == batch["id"]
        assert "alpha" in backend.plain_text() and "beta" in backend.plain_text()
        assert view._permits("swarm.stop") and not view._permits("swarm.retry") and not host.turn.done()
        advance.set()
        key = f"{batch['id']}/1"
        await wait_for(lambda: "First worker finished." in view.graph.model.node(key).detail)
        backend.push_event(emitter.emit("input.key.pressed", {"key": "Esc", "repeat": False}))
        await wait_for(lambda: host.swarm_roster is None)
        await wait_for(lambda: "Swarm · 1/2 completed · 1 running" in backend.plain_text())
        assert host.composer.value == draft and host.composer.cursor == cursor
        assert host.composer.tree.focused_widget is host.composer
        await submit("/cancel")
        await wait_for(lambda: host.turn.cancelled())
        await wait_for(lambda: host.swarm_progress.text == "")
        assert ledger.status(budget_id)["held"] == 10
        assert batch["id"] in backend.plain_text()
    finally:
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("control", ["composer", "roster"])
async def test_owner_stops_one_selected_review_at_80_columns(tmp_path, monkeypatch, control):
    from avui.runtime import EventEmitter, VirtualClock

    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.plugins.swarm import LocalSwarm
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.tool_dispatch import ToolDispatcher

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    entered = asyncio.Event()
    release_stop = asyncio.Event()
    calls = []

    class Provider:
        async def chat(self, message, **kwargs):
            item = message.split()[-1]
            calls.append(item)
            if item == "alpha":
                entered.set()
                await asyncio.Event().wait()
            return "Checked. GOAL_COMPLETE"

    class Session(ReviewSession):
        async def _chat(self, prompt):
            self.result = await self._swarm.run("Review", "Check {{item}}", ["alpha", "beta"])

    session = Session()
    provider = Provider()
    files = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
    await files.initialize()
    dispatcher = ToolDispatcher(provider, "parent", tools=files.get_tools())
    plugin = SubagentsPlugin({"max_parallel": 1})
    await plugin.initialize()
    plugin.set_llmcore(provider)
    plugin.configure_parent(dispatcher=dispatcher)
    session._swarm = LocalSwarm(dispatcher, plugin)
    session._swarm.set_enabled(True)
    backend = HeadlessBackend(HeadlessConfig(Size(80, 24)))
    host = WairuAvui(session, backend)
    mounted = asyncio.create_task(host.run())

    async def submit(text):
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text(text)
        assert host.composer.submit()

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        await submit("Review both")
        await asyncio.wait_for(entered.wait(), 5)
        await wait_for(lambda: "Swarm · 0/2 completed · 1 running · 1 queued" in backend.plain_text())
        await submit("/swarm status")
        await wait_for(lambda: "Member 1" in backend.plain_text() and "alpha" in backend.plain_text())
        if control == "roster":
            draft = "Keep this draft while stopping one worker."
            host.composer.set_text(draft)
            emitter = EventEmitter(lambda: 1, VirtualClock(), "owner-roster-stop")

            def keypress(key):
                backend.push_event(emitter.emit("input.key.pressed", {"key": key, "repeat": False}))

            keypress("F2")
            await wait_for(lambda: host.swarm_roster is not None and "c Stop selected members" in backend.plain_text())
            view = host.swarm_roster
            with pytest.raises(ValueError, match="generation changed"):
                await view._action("swarm.stop", {"member": 1, "generation": 2})
            submitted = asyncio.Event()
            stop = session._swarm.stop_roster_members

            def stop_after_close(*args):
                request = stop(*args)

                async def send():
                    submitted.set()
                    await release_stop.wait()
                    return await request

                return send()

            monkeypatch.setattr(session._swarm, "stop_roster_members", stop_after_close)
            keypress("Down")
            await wait_for(lambda: view.graph.selected_node.task_id == f"{view.batch}/1")
            keypress("Space")
            await wait_for(lambda: view.graph.selected_task_ids == (f"{view.batch}/1",))
            backend.push_event(emitter.emit("input.text", {"text": "c"}))
            await asyncio.wait_for(submitted.wait(), timeout=4)
            keypress("Esc")
            await wait_for(lambda: host.swarm_roster is None)
            assert host.composer.value == draft
            release_stop.set()
        else:
            await submit("/swarm stop 1")
        await wait_for(lambda: host.turn.done())
        if control == "composer":
            await wait_for(lambda: "Stop requested for member 1" in backend.plain_text())
        assert calls == ["alpha", "beta"]
        roster = read_swarm(default_journal(), str(tmp_path), session.result["batch_id"])
        assert [m["state"] for m in roster["members"]] == ["cancelled", "completed"]
    finally:
        release_stop.set()
        host.app.stop(reason="test complete")
        await mounted


def _terminal_fixture_environment(env):
    import os

    checkout = str(Path(__file__).resolve().parents[2])
    paths = [checkout, *filter(None, env.get("PYTHONPATH", "").split(os.pathsep))]
    return {**env, "PYTHONPATH": os.pathsep.join(dict.fromkeys(paths))}


def run_terminal_case(command, env, actions, *, cwd=None, dimensions=(30, 105), line_input=True, visible=False,
                      shutdown_timeout=5):
    """Drive a PTY using byte markers on the wire and string markers on screen."""
    import os
    import select
    import struct
    import subprocess
    import time

    fcntl = pytest.importorskip("fcntl")
    pty = pytest.importorskip("pty")
    termios = pytest.importorskip("termios")

    # Child sessions can import fixture modules even when their cwd is a sandbox.
    env = _terminal_fixture_environment(env)
    master, slave = pty.openpty()
    process = None
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", *dimensions, 0, 0))
        before = termios.tcgetattr(slave)
        process = subprocess.Popen(
            command,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            cwd=cwd,
            start_new_session=True,
        )
        data = bytearray()
        screen = None
        markers = [marker for condition, _ in actions
                   for marker in (condition if isinstance(condition, tuple) else (condition,))]
        if visible or any(isinstance(marker, str) for marker in markers):
            from avui.testing import VtScreen

            screen = VtScreen(Size(*reversed(dimensions)))

        def read_frame():
            chunk = os.read(master, 32768)
            data.extend(chunk)
            if screen is not None:
                screen.feed(chunk)

        def contains(marker):
            if isinstance(marker, str):
                return marker in screen.plain_text()
            if visible:
                return marker.decode() in screen.plain_text()
            return marker in data

        def expect(marker):
            deadline = time.monotonic() + 20

            def reached():
                if callable(marker):
                    return marker()
                if isinstance(marker, tuple):
                    return all(map(contains, marker))
                return contains(marker) if isinstance(marker, (bytes, str)) else marker.exists()

            while not reached():
                assert process.poll() is None and time.monotonic() < deadline, (
                    marker, bytes(data[-3000:]), screen.plain_text() if screen is not None else None,
                )
                if select.select([master], [], [], 0.1)[0]:
                    read_frame()

        for marker, reply in actions:
            expect(marker)
            data.clear()
            os.write(master, (reply() if callable(reply) else reply) + (b"\r" if line_input else b""))
        deadline = time.monotonic() + shutdown_timeout
        while process.poll() is None and time.monotonic() < deadline:
            if select.select([master], [], [], min(0.1, max(0, deadline - time.monotonic())))[0]:
                read_frame()
        assert process.wait(timeout=0) == 0, bytes(data[-3000:])
        assert termios.tcgetattr(slave) == before
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        os.close(master)
        os.close(slave)


def test_copy_emits_the_exact_terminal_clipboard_request(tmp_path):
    import os
    from base64 import b64encode

    reply = "Café **bold**\n    indented\n"
    entry = f'''
import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

class Session(ReviewSession):
    def get_transcript(self):
        return [{{"role": "assistant", "content": {reply!r}}}]

asyncio.run(WairuAvui(Session()).run())
'''
    env = {key: value for key, value in os.environ.items() if key not in ("DISPLAY", "WAYLAND_DISPLAY")}
    env.update(TERM="xterm-256color", PATH="")
    sequence = b"\x1b]52;c;" + b64encode(reply.encode()) + b"\x07"
    run_terminal_case([sys.executable, "-c", entry], env, [
        (b"Enter sends", b"/copy"),
        ((sequence, b"Sent reply to terminal clipboard"), b"/quit"),
    ], cwd=tmp_path)


def test_operator_can_type_and_approve_in_a_real_terminal():
    import os
    import sys
    from pathlib import Path

    run_terminal_case(
        [sys.executable, str(Path(__file__).resolve())],
        {**os.environ, "TERM": "xterm-256color"},
        [(b"Enter sends", b"review"), (b"/allow 1", b"/allow 1"), (b"Approved.", b"/quit")],
    )


def test_ctrl_c_quit_confirmation_restores_the_real_terminal():
    import os
    import sys

    run_terminal_case(
        [sys.executable, str(Path(__file__).resolve())],
        {**os.environ, "TERM": "xterm-256color"},
        [(b"Enter sends", b"\x03\x03"), (b"Quit Wairu?", b"\t\r")],
        line_input=False,
    )


def test_ctrl_g_edits_an_unsent_draft_and_reacquires_the_real_terminal(tmp_path):
    import os
    import shlex
    import sys

    editor = tmp_path / "editor command.py"
    editor.write_text(
        "import os, stat, sys\n"
        "from pathlib import Path\n"
        "assert sys.argv[1] == 'option with spaces'\n"
        "draft = Path(sys.argv[2])\n"
        "assert stat.S_IMODE(draft.stat().st_mode) == 0o600\n"
        "assert stat.S_IMODE(draft.parent.stat().st_mode) == 0o700\n"
        "assert all(os.isatty(fd) for fd in (0, 1, 2))\n"
        "assert draft.read_text() == 'Before editing'\n"
        "Path('editor-scratch').write_text(str(draft.parent))\n"
        "print('Editor has the terminal', flush=True)\n"
        "assert input() == 'save'\n"
        "draft.write_bytes(b'Edited draft\\r\\nSecond\\x1b[31m line')\n"
    )
    program = (
        "import asyncio; from pathlib import Path\n"
        "from tests.unit.test_avui_app import ReviewSession\n"
        "from wairu.tui.avui_app import WairuAvui\n"
        "class Session(ReviewSession):\n"
        "    async def _chat(self, prompt):\n"
        "        assert Path('operator-enter').exists()\n"
        "        assert prompt == 'Edited draft\\nSecond line'\n"
        "        Path('dispatched').touch()\n"
        "        self.ui.assistant_message('Edited draft was sent.')\n"
        "asyncio.run(WairuAvui(Session()).run())"
    )

    def send():
        assert not (tmp_path / "dispatched").exists()
        assert not Path((tmp_path / "editor-scratch").read_text()).exists()
        (tmp_path / "operator-enter").touch()
        return b"\r"

    configure = "/editor " + shlex.join([sys.executable, str(editor), "option with spaces"])
    run_terminal_case(
        [sys.executable, "-B", "-c", program],
        {**os.environ, "TERM": "xterm-256color", "VISUAL": "false", "TMPDIR": str(tmp_path)},
        [
            (b"Enter sends", configure.encode() + b"\r"),
            (b"Editor from /editor", b"Before editing\x07"),
            (b"Editor has the terminal", b"save\r"),
            (b"Second line", send),
            (b"Edited draft was sent.", b"/quit\r"),
        ],
        cwd=tmp_path, line_input=False,
    )
    assert (tmp_path / "dispatched").exists()


def test_attached_avui_edits_with_the_local_editor(tmp_path):
    import os
    import shlex
    import sys

    edit = (
        "import sys; from pathlib import Path; "
        "draft = Path(sys.argv[1]); assert draft.read_text() == 'Local note'; draft.write_text('Edited locally')"
    )
    program = (
        "import asyncio\n"
        "from wairu.tui.turn_observer import TurnObserver\n"
        "async def wait_for_host(): await asyncio.Event().wait()\n"
        "observer = TurnObserver('unused', '.', 'unused', conversation=True)\n"
        "observer._follow = wait_for_host\n"
        "asyncio.run(observer.run())"
    )
    run_terminal_case(
        [sys.executable, "-B", "-c", program],
        {**os.environ, "TERM": "xterm-256color", "VISUAL": shlex.join([sys.executable, "-B", "-c", edit])},
        [(b"Connecting to shared host", b"Local note\x07"), (b"Edited locally", b"\x01/quit\r")],
        cwd=tmp_path, line_input=False,
    )


async def test_recovered_archive_receipt_keeps_the_next_review(tmp_path):
    from wairu.tui.turn_observer import TurnObserver

    backend = HeadlessBackend(HeadlessConfig(Size(80, 24)))
    observer = TurnObserver("unused", tmp_path, "anchor", conversation=True, backend=backend)
    observer.unconfirmed_archive = "original", 17
    observer.archive_review = "original", 17
    read_started, release = asyncio.Event(), asyncio.Event()

    async def inspect_archive(turn_id):
        assert turn_id == "original"
        read_started.set()
        await release.wait()
        return {
            "turn_id": turn_id, "reviewed_at": 17, "state": "archived", "message_count": 3,
            "unconfirmed": {"model_step": None, "session_hook": False, "effects": [], "effect_count": 0},
        }

    client = SimpleNamespace(hello={"capabilities": ["turn.archive.inspect"]}, inspect_archive=inspect_archive)
    pending = asyncio.create_task(observer._refresh_archive(client))
    await read_started.wait()
    observer.archive_review = "next", 5
    release.set()
    await pending
    assert observer.archive_review == ("next", 5)
    assert observer.unconfirmed_archive is None
    assert "3 verified pre-turn messages" in observer.model.blocks[-1].content


def test_ctrl_c_in_the_external_editor_returns_to_the_original_draft(tmp_path, monkeypatch):
    import os
    import shlex
    import sys

    pytest.importorskip("pty")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "assert Path(sys.argv[1]).read_text() == 'Original draft'\n"
        "try:\n"
        "    print('Editor waiting', flush=True)\n"
        "    input()\n"
        "except KeyboardInterrupt:\n"
        "    raise SystemExit(130)\n"
    )
    env = {**os.environ, "TERM": "xterm-256color", "VISUAL": shlex.join([sys.executable, "-B", "-c", script])}
    with Peer([sys.executable, str(Path(__file__).resolve())], _terminal_fixture_environment(env),
              tmp_path, 35, tmp_path / "terminal.log") as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"Original draft\x07")
        peer.terminal(b"Editor waiting")
        peer.send(b"\x03")
        peer.terminal(b"exited with status 130")
        peer.send(b"\x07")
        peer.terminal(b"Editor waiting")
        peer.send(b"\r")
        peer.terminal(b"Original draft")
        peer.send(b"\x01/quit\r")
        assert peer.process.wait(timeout=5) == 0


def test_file_picker_and_quote_keep_a_previewed_draft_until_enter(tmp_path):
    import hashlib
    import os
    import sys

    source = tmp_path / "spec v2.md"
    original = "header\n  original\nlast\n".encode()
    source.write_bytes(original)
    revision = hashlib.sha256(original).hexdigest()
    program = (
        "import asyncio, sys\n"
        "from pathlib import Path\n"
        "from tests.unit.test_avui_app import ReviewSession\n"
        "from wairu.tui.avui_app import WairuAvui\n"
        "class Session(ReviewSession):\n"
        "    async def _chat(self, prompt):\n"
        "        if prompt.startswith('Review @'):\n"
        "            assert Path('send-mention').exists()\n"
        "            assert prompt.strip() == 'Review @\"spec v2.md\"'\n"
        "            self.ui.assistant_message('Received the selected path.')\n"
        "        else:\n"
        "            assert Path('send-quote').exists()\n"
        "            assert f'sha256:{sys.argv[1]}' in prompt\n"
        "            assert '2|  original\\n3|last' in prompt\n"
        "            self.ui.assistant_message('Received the exact staged quote.')\n"
        "asyncio.run(WairuAvui(Session()).run())"
    )

    def send_mention():
        (tmp_path / "send-mention").touch()
        return b"\r"

    def send_quote():
        source.write_text("changed after preview\n")
        (tmp_path / "send-quote").touch()
        return b"\r"

    run_terminal_case(
        [sys.executable, "-B", "-c", program, revision],
        {**os.environ, "TERM": "xterm-256color"},
        [
            (b"Enter sends", b"Review @spec\t"),
            (b"Enter inserts path", b"\r"),
            (b'@"spec v2.md"', send_mention),
            (b"Received the selected path.", b'/quote "spec v2.md" 2 3\r'),
            (b"Quote added to draft", send_quote),
            (b"Received the exact staged quote.", b"/quit\r"),
        ],
        cwd=tmp_path, line_input=False,
    )


@pytest.mark.parametrize("entry", [
    "terminal-uris",
    "quoted-paths",
    pytest.param("desktop", marks=pytest.mark.skipif(sys.platform != "linux", reason="Linux clipboard")),
])
def test_file_selection_inserts_references_and_stages_images_in_a_real_terminal(tmp_path, entry):
    import os
    import shlex
    from base64 import b64decode

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    note = workspace / "repro notes.md"
    note.write_text("File content should remain available to the read tool.")
    image = tmp_path / "screenshot.gif"
    encoded = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
    image.write_bytes(b64decode(encoded))
    uris = f"{note.as_uri()}\r\n{image.as_uri()}\r\n"
    env = {**os.environ, "TERM": "xterm-256color"}
    if entry == "desktop":
        helper = tmp_path / "xclip"
        helper.write_text(
            f"#!{sys.executable} -B\n"
            "import sys\n"
            "assert sys.argv[1:5] == ['-selection', 'clipboard', '-out', '-target']\n"
            "if sys.argv[5] == 'TARGETS':\n"
            "    print('UTF8_STRING\\ntext/uri-list')\n"
            "elif sys.argv[5] == 'text/uri-list':\n"
            f"    sys.stdout.write({uris!r})\n"
            "else:\n"
            "    raise SystemExit(1)\n"
        )
        helper.chmod(0o700)
        env.update(PATH=str(tmp_path) + os.pathsep + env["PATH"], DISPLAY=":clipboard-fixture")
        env.pop("WAYLAND_DISPLAY", None)
        paste = b"\x16"
    elif entry == "quoted-paths":
        paste = b"/attach " + b"\x1b[200~" + shlex.join([note.name, str(image)]).encode() + b"\x1b[201~\r"
    else:
        paste = b"\x1b[200~" + uris.encode() + b"\x1b[201~"

    program = (
        "import asyncio, sys\nfrom pathlib import Path\n"
        "from tests.unit.test_avui_app import ReviewSession\n"
        "from wairu.tui.avui_app import WairuAvui\n"
        "class Session(ReviewSession):\n"
        "    staged_images = ()\n"
        "    def append_prepared_draft_images(self, images):\n"
        "        self.staged_images += tuple(images)\n"
        "    def release_staged_images(self, selected):\n"
        "        assert selected == self.staged_images\n"
        "        self.staged_images = ()\n"
        "    def check_draft_image_route(self, prompt): pass\n"
        "    async def _chat(self, prompt, *, draft_images=None):\n"
        "        assert Path('explicit-submit').exists()\n"
        "        assert prompt.strip() == '@\"repro notes.md\"'\n"
        "        assert draft_images == ({'data': sys.argv[1], 'media_type': 'image/gif'},)\n"
        "        self.ui.assistant_message('Received the staged file selection.')\n"
        "        return True\n"
        "asyncio.run(WairuAvui(Session()).run())"
    )

    def send():
        image.unlink()
        (workspace / "explicit-submit").touch()
        return b"\r"

    run_terminal_case(
        [sys.executable, "-B", "-c", program, encoded], env,
        [(b"Enter sends", paste), (b'@"repro notes.md"', send),
         (b"Received the staged file selection.", b"/quit\r")],
        cwd=workspace, line_input=False,
    )


def test_run_cli_avui_approves_edit_and_cancels_a_live_verifier(tmp_path):
    import os
    import sys
    from pathlib import Path

    target = tmp_path / "hello.txt"
    target.write_text("old text\n")
    cfg = tmp_path / "wairu.toml"
    cfg.write_text(
        '[llmcore]\ndefault_provider="fixture"\ndefault_model="model"\n'
        '[providers.fixture]\ntype="fixture"\ndefault_model="model"\n'
        '[storage.vector]\ntype=""\n'
        '[storage.session]\ntype="json"\n'
        f"path={json.dumps(str(tmp_path / 'sessions'))}\n"
        '[embedding]\nenabled=false\n[wairu.protocol]\ntool_loop="coding"\n'
        '[wairu.plugins.files]\nallowed_dirs=["."]\n'
    )
    child_env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "TERM": "xterm-256color",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    if os.environ.get("PYTHONPATH"):
        child_env["PYTHONPATH"] = os.pathsep.join(
            str(Path(p).resolve()) for p in os.environ["PYTHONPATH"].split(os.pathsep)
        )
    run_terminal_case(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            str(cfg),
            "run",
            "--tui-backend",
            "avui",
            "--engine",
            "lite",
            "--provider",
            "fixture",
            "--model",
            "model",
        ],
        child_env,
        [
            (b"Enter sends", b"Change hello.txt"),
            (b"/allow 1", b"/allow 1"),
            (b"File updated", b"Start verifier"),
            (b"/allow 2", b"/allow 2"),
            (tmp_path / "verifier.ready", b"/usage last"),
            ((b"Esc hides", b"Usage"), b"/cancel"),
            (b"Turn cancelled", b"/quit"),
        ],
        cwd=tmp_path,
    )
    assert target.read_bytes() == b"new text\n"
    import fcntl

    with (tmp_path / "verifier.lock").open("rb") as probe:
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)


async def test_attached_terminal_displays_the_admitted_worker_role(tmp_path, monkeypatch):
    import os
    import sys

    from tests.integration.test_swarm_recovery import make_swarm
    from wairu.sessions.journal import default_journal

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    swarm = await make_swarm(tmp_path)
    swarm.journal = default_journal()
    swarm.set_enabled(True, roles=["wairu/subagents/roles/recovery"])
    result = await swarm.run("Review", "Review {{item}}", ["alpha", "beta"],
                             member_roles=[swarm.role_grants[0], None])
    assert result["ok"], result
    cmd = [sys.executable, "-c", "from wairu.cli.main import main; main()", "swarm", "attach", result["batch_id"]]
    await asyncio.to_thread(run_terminal_case, cmd, {**os.environ, "TERM": "xterm-256color"},
                            [(b"Recovery reviewer", b"\x11")], cwd=tmp_path,
                            dimensions=(24, 80), line_input=False)


async def test_separate_cli_graph_reattaches_and_stops_selected_worker_at_80_columns(tmp_path, monkeypatch):
    import inspect
    import os
    import sys

    from avui import Application

    from tests.integration.test_swarm_recovery import make_swarm
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_receipts import read_swarm

    if "agent_task_action_service" not in inspect.signature(Application).parameters:
        pytest.skip("requires AVUI facade graph actions")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    entered = asyncio.Event()
    swarm = await make_swarm(tmp_path, started=entered)
    journal = default_journal()
    swarm.journal = journal
    task = asyncio.create_task(swarm.run("Review", "Review {{item}}", ["alpha", "beta", "gamma"]))
    try:
        # The worker enters after the first durable journal write on a cold checkout.
        await asyncio.wait_for(entered.wait(), 20)
        batch = journal.streams(str(tmp_path), "swarm")[0]["id"]
        cmd = [sys.executable, "-c", "from wairu.cli.main import main; main()", "swarm", "attach", batch]
        env = {**os.environ, "TERM": "xterm-256color"}
        async def terminal(actions):
            await asyncio.to_thread(run_terminal_case, cmd, env, actions, cwd=tmp_path,
                                    dimensions=(24, 80), line_input=False)
        await terminal([(b"Stop selected member", b"\x11")])
        assert not task.done()
        await terminal([(b"Stop selected member", b"\x1bOB\x1bOBc"), (b"Stop requested for member 2", b"\x11")])
        result = await asyncio.wait_for(task, 30)
        assert not result["ok"]
        roster = read_swarm(journal, str(tmp_path), batch)
        assert [m["state"] for m in roster["members"]] == ["completed", "cancelled", "completed"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_attached_composer_queues_a_generation_bound_message_from_a_real_terminal(tmp_path, monkeypatch):
    import os
    import sys
    import time

    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_peers import peer_grant
    from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    db = default_journal()
    batch = SwarmReceipts(db, str(tmp_path), "owner")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "inspect files",
        "items": ["alpha", "beta"], "member_control": 1, "steering": 1,
        "peer_messages": peer_grant([1, 2]), "generation_deadline": time.time() + 300,
    })
    cmd = [sys.executable, "-c", "from wairu.cli.main import main; main()", "swarm", "attach", batch.id]
    await asyncio.to_thread(run_terminal_case, cmd, {**os.environ, "TERM": "xterm-256color"},
                            [(b"GEN MEMBER TEXT", b"\t1 2 Read the changelog\r"),
                             (b"Queued message", b"/revoke-peers 1\r"),
                             (b"Peer messaging revoked", b"\x11")],
                            cwd=tmp_path, dimensions=(24, 80), line_input=False)
    roster = read_swarm(db, str(tmp_path), batch.id)
    assert roster["peer_messages_revoked"]
    assert "messages" not in roster["members"][0]
    assert roster["members"][1]["messages"][0]["state"] == "queued"


async def test_attached_terminal_retry_waits_for_the_opted_in_parent_to_be_idle(tmp_path, monkeypatch):
    import inspect
    import os
    import sys

    from avui import Application

    from tests.integration.test_swarm_recovery import make_swarm
    from wairu.repl.commands import REPLCommandHandler
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
    from wairu.sessions.swarm_retry import batch_retries as requests
    from wairu.subagents import SubagentResult

    if "agent_task_action_service" not in inspect.signature(Application).parameters:
        pytest.skip("requires AVUI facade graph actions")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    swarm = await make_swarm(tmp_path)
    journal, workspace = default_journal(), str(tmp_path)
    swarm.journal = journal
    batch = SwarmReceipts(journal, workspace, "parent")
    _, policy = swarm.plugin.review_scope()
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "parent", "description": "inspect files",
        "prompt_template": "Review {{item}}", "items": ["alpha", "beta", "gamma"],
        "member_control": 1, "policy": policy,
    })
    await batch.member_event(1, SubagentResult(ok=True))
    await batch.member_event(2, SubagentResult(error="previous failure"))
    await batch.record("close", "batch.closed", {"state": "partial"})
    holding, release = asyncio.Event(), asyncio.Event()

    class Parent(ReviewSession):
        active_engine = "lite"
        _swarm = swarm

        async def _chat(self, prompt):
            holding.set()
            await release.wait()

    parent = Parent()
    parent._command_handler = REPLCommandHandler(parent)
    backend = HeadlessBackend(HeadlessConfig(Size(100, 26)))
    host = WairuAvui(parent, backend)
    mounted = asyncio.create_task(host.run())
    command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "swarm", "attach", batch.id]

    async def submit(text):
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text(text)
        assert host.composer.submit()

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        assert host._retry_owner() is None
        await submit("/swarm on --accept-retries")
        await wait_for(lambda: swarm.accept_attached_retries and host.turn.done())
        await submit("Wait here")
        await asyncio.wait_for(holding.wait(), 4)
        await asyncio.to_thread(
            run_terminal_case, command, {**os.environ, "TERM": "xterm-256color"},
            [(b"Stop selected member", b"\x1bOB\x1bOBr"), (b"Retry queued", b"\x11")],
            cwd=tmp_path, dimensions=(24, 80), line_input=False,
        )
        [request] = requests(journal, workspace, batch.id)
        assert request["members"] == [2] and request["state"] == "queued"
        assert not (tmp_path / "invocations").exists()
        release.set()
        await wait_for(lambda: "Attached retry" in backend.plain_text(), timeout=30)
        [request] = requests(journal, workspace, batch.id)
        assert request["state"] == "admitted" and request["admitted_generation"] == 2
        roster = read_swarm(journal, workspace, batch.id)
        assert [m["state"] for m in roster["members"]] == ["completed", "completed", "queued"]
        assert (tmp_path / "invocations").read_text().splitlines() == ["beta"]
    finally:
        release.set()
        host.app.stop(reason="test complete")
        await mounted


async def test_busy_parent_steering_keeps_draft_until_admission():
    admitted = asyncio.Event()
    class Swarm:
        async def revoke_active_peers(self, generation):
            if generation != 3:
                raise ValueError("Stale generation")
            return {"peer_messages": "revoked", "generation": generation}

        async def revoke_worker_group(self, group):
            assert group == "operator-group"
            return {"group_id": group, "revoked": True}

        async def steer_active_member(self, member, text):
            assert text == "Review again"
            await admitted.wait()
            if member != 2:
                raise ValueError("Member already closed")
            return {"member": member, "generation": 3, "sequence": 5}

        async def worker_address(self, worker):
            assert worker == "original/2"
            return {
                "worker_id": worker, "target": "successor/1", "generation": 3,
                "accepts_messages": True,
            }

        async def steer_worker(self, worker, target, generation, text):
            assert (worker, target, generation, text) == ("original/2", "successor/1", 3, "Review again")
            return {
                "worker_id": worker, "target": target, "generation": generation,
                "sequence": 6, "message_id": "operator-id",
            }

    session = ReviewSession()
    session._swarm = Swarm()
    host = WairuAvui(session, HeadlessBackend(HeadlessConfig(Size(80, 24))))
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: getattr(session, "ui", None) is host)
        host.turn = asyncio.create_task(asyncio.Event().wait())
        draft = "/swarm steer 1 Review again"
        host.composer.set_text(draft)
        assert host.composer.submit()
        assert host.composer.submission_pending and host.composer.value == draft
        admitted.set()
        await wait_for(lambda: not host.composer.submission_pending)
        assert host.composer.value == draft
        host.composer.set_text("/swarm steer 2 Review again")
        assert host.composer.submit()
        await wait_for(lambda: not host.composer.submission_pending)
        assert host.composer.value == ""
        assert any("Queued message 5 for member 2" in b.content for b in host.model.blocks)
        for gen in (2, 3):
            command = f"/swarm revoke-peers {gen}"
            host.composer.set_text(command)
            assert host.composer.submit()
            await wait_for(lambda: not host.composer.submission_pending)
            assert host.composer.value == ("" if gen == 3 else command)
        assert any("Peer messaging revoked for generation 3" in b.content for b in host.model.blocks)
        for command, expect in [
            ("/swarm address original/2", "Worker original/2 · successor/1"),
            ("/swarm steer-worker original/2 successor/1 3 Review again", "ID operator-id"),
            ("/swarm revoke-peer-group operator-group", "Peer group operator-group revoked."),
        ]:
            host.composer.set_text(command)
            assert host.composer.submit()
            await wait_for(lambda: not host.composer.submission_pending)
            assert host.composer.value == "" and not host.turn.done()
            assert any(expect in b.content for b in host.model.blocks)
    finally:
        admitted.set()
        host.app.stop(reason="test complete")
        await run


async def test_plan_inspection_reads_the_saved_draft_during_an_active_turn():
    calls = []

    class PlanSession(ReviewSession):
        async def review_session_plan(self, arguments):
            calls.append(arguments)
            return "Plan revision 2 · Repair the failing check"

    session = PlanSession()
    backend = HeadlessBackend(HeadlessConfig(Size(100, 26)))
    host = WairuAvui(session, backend)
    mounted = asyncio.create_task(host.run())
    release = asyncio.Event()
    try:
        await wait_for(lambda: getattr(session, "ui", None) is host)
        turn = host.turn = asyncio.create_task(release.wait())
        host.composer.set_text("/plan show")
        assert host.composer.submit()
        await wait_for(lambda: "Repair the failing check" in backend.plain_text())
        assert calls == ["show"] and host.composer.value == ""
        assert host.turn is turn and not turn.done()

        draft = "/plan accept 2 " + "a" * 64
        host.composer.set_text(draft)
        assert host.composer.submit()
        assert host.composer.value == draft and host._held_slash_command == (draft, turn)
        assert calls == ["show"]
    finally:
        release.set()
        host.app.stop(reason="test complete")
        await mounted


async def test_busy_slash_command_keeps_draft_until_ready():
    release = asyncio.Event()
    old_release = asyncio.Event()
    session = ReviewSession()
    host = WairuAvui(session, HeadlessBackend(HeadlessConfig(Size(80, 24))))
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: getattr(session, "ui", None) is host)
        old_turn = asyncio.create_task(old_release.wait())
        host.turn = old_turn
        draft = "/undo"
        host.composer.set_text(draft)
        assert host.composer.submit()
        await wait_for(lambda: not host.composer.submission_pending)
        assert host.composer.value == draft
        assert host._held_slash_command == (draft, host.turn)
        assert host.status.text == "Command kept · Wait for the turn to finish"
        assert "Command kept · Wait for the turn to finish" in host.notices.history_text()

        # Editing the draft drops the marker and its visible cue.
        host.composer.set_text("edited")
        assert host._held_slash_command is None
        assert "Command kept" not in host.status.text
        assert "Command kept" not in host.live_activity.text

        host.composer.set_text(draft)
        assert host.composer.submit()
        await wait_for(lambda: not host.composer.submission_pending)
        assert host._held_slash_command == (draft, host.turn)

        # Replacing the old owner with a new active turn keeps the newer draft
        # and its owner together; the old task's completion settles nothing.
        host.turn = asyncio.create_task(release.wait())
        host.composer.set_text(draft)
        assert host.composer.submit()
        await wait_for(lambda: not host.composer.submission_pending)
        assert host._held_slash_command == (draft, host.turn)

        old_release.set()
        await old_turn
        host._show_live_activity()  # the 250 ms poll path
        assert host._held_slash_command == (draft, host.turn)
        assert host._held_slash_ready() is False
        assert host.live_activity.text != "Command kept · Enter runs it"

        # A final assistant message paints before the turn actually settles.
        host.assistant_message("Final.")
        await wait_for(lambda: any("Final." in b.content for b in host.model.blocks))
        assert host._held_slash_ready() is False

        calls = []

        async def fake_process(text):
            calls.append(text)

        host._process = fake_process
        release.set()
        await wait_for(lambda: host.live_activity.text == "Command kept · Enter runs it")
        assert host.status.text == "Command kept · Enter runs it"
        assert calls == []  # readiness never auto-dispatches the retained draft

        assert host.composer.submit()
        await wait_for(lambda: calls == [draft])
        assert host.composer.value == ""
        assert host._held_slash_command is None
        assert "Command kept" not in host.live_activity.text
    finally:
        old_release.set()
        release.set()
        host.app.stop(reason="test complete")
        await run


async def test_historical_graph_addresses_a_successor_in_a_real_terminal(tmp_path, monkeypatch):
    import os
    import sys

    from tests.unit.test_swarm_addresses import continuation, open_batch
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_addresses import read_worker_message
    from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
    from wairu.subagents import SubagentResult

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    journal, workspace, parent = default_journal(), str(tmp_path), "owner"
    source = await open_batch(journal, workspace, parent)
    await source.member_event(1, SubagentResult(ok=True))
    worker = f"{source.id}/1"
    successor = SwarmReceipts(journal, workspace, parent)
    await successor.record("open", "batch.opened", continuation(source, worker))
    target = f"{successor.id}/1"
    command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "swarm", "attach", source.id]

    await asyncio.to_thread(
        run_terminal_case, command, {**os.environ, "TERM": "xterm-256color"},
        [(b"GEN MEMBER TEXT", f"\t/address {worker}\r".encode()),
         (f"Head {target}".encode(), f"/steer-worker {worker} {target} 1 Review again\r".encode()),
         (b"Queued message", b"\x11")],
        cwd=tmp_path, dimensions=(27, 82), line_input=False,
    )
    original = read_swarm(journal, workspace, source.id)
    assert "messages" not in original["members"][0]
    current = read_swarm(journal, workspace, successor.id)
    [stored] = current["members"][0]["messages"]
    receipt = read_worker_message(journal, workspace, parent, worker, stored["client_message_id"])
    assert receipt["state"] == "queued" and receipt["target"] == target
    assert receipt["text"] == "Review again"


async def test_attached_terminal_revokes_an_inspected_peer_group(tmp_path, monkeypatch):
    import os
    import sys
    import time

    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_peer_groups import create_peer_group, read_peer_group
    from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    journal, workspace, parent = default_journal(), str(tmp_path), "parent"
    group = create_peer_group(journal, workspace, parent)
    batch = SwarmReceipts(journal, workspace, parent)
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": parent, "description": "review", "items": ["alpha", "beta"],
        "steering": 1, "peer_group": group, "generation_deadline": time.time() + 300,
    })
    command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "swarm", "attach", batch.id]
    await asyncio.to_thread(
        run_terminal_case, command, {**os.environ, "TERM": "xterm-256color"},
        [(b"GEN MEMBER TEXT", f"\t/revoke-peer-group {group}\r".encode()),
         (f"Peer group {group} revoked".encode(), b"\x11")],
        cwd=tmp_path, dimensions=(25, 85), line_input=False,
    )
    assert read_peer_group(journal, workspace, parent, group)["revoked"]
    assert read_swarm(journal, workspace, batch.id)["peer_group_revoked"]


async def test_attached_terminal_revokes_one_pending_native_wake_grant(tmp_path, monkeypatch):
    import os
    import sys

    from tests.unit.test_swarm_peer_wakes import authorize, branches, native
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_peer_groups import read_peer_group
    from wairu.sessions.swarm_wake import read_wake

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    journal = default_journal()
    scope, _, group, source, parked = await branches(tmp_path, journal=journal, workspace=str(tmp_path))
    target = f"{parked.id}/1"
    grant = authorize(scope, group, source, 1, target)
    queued = native(source, group, 1, target)
    command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "swarm", "attach", source.id]
    await asyncio.to_thread(
        run_terminal_case, command, {**os.environ, "TERM": "xterm-256color"},
        [(b"GEN MEMBER TEXT", f"\t/revoke-peer-wake {group} {grant['id']}\r".encode()),
         (f"Wake grant {grant['id']} revoked".encode(), b"\x11")],
        cwd=tmp_path, dimensions=(26, 92), line_input=False,
    )
    [saved] = read_peer_group(*scope, group)["wake_grants"]
    assert saved["revoked"] and saved["activations"] == 0
    assert not read_peer_group(*scope, group)["revoked"]
    assert read_wake(*scope, queued["id"])["state"] == "blocked"


async def test_attached_terminal_queues_a_wake_for_an_opted_in_parent(tmp_path, monkeypatch):
    import os
    import sys

    from tests.integration.test_swarm_continuation_recovery import open_swarm
    from tests.integration.test_swarm_steering import require_steering
    from wairu.repl.commands import REPLCommandHandler
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_wake import list_wakes, read_wake

    require_steering()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    journal, workspace = default_journal(), str(tmp_path)
    client, original = await open_swarm(tmp_path)
    original.journal = journal
    try:
        source = await original.run("seed", "Review {{item}}", ["alpha", "beta"])
        assert source["ok"], source
    finally:
        await client.close()
    worker = source["members"][0]["agent_id"]
    calls = []

    async def activated(*, context, **kwargs):
        calls.append(context[-1].content)
        return {"content": "Reviewed. GOAL_COMPLETE", "model": "review"}

    client, swarm = await open_swarm(tmp_path, generate_override=activated)
    swarm.journal = journal
    session = ReviewSession()
    session.active_engine = "lite"
    session._swarm = swarm
    session._command_handler = REPLCommandHandler(session)
    host = WairuAvui(session, HeadlessBackend(HeadlessConfig(Size(95, 25))))
    mounted = asyncio.create_task(host.run())
    command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "swarm", "attach", source["batch_id"]]
    try:
        await wait_for(lambda: getattr(session, "ui", None) is host)
        await asyncio.to_thread(
            run_terminal_case, command, {**os.environ, "TERM": "xterm-256color"},
            [(b"GEN MEMBER TEXT", f"\t/address {worker}\r".encode()),
             (b"wake generation 1", f"/wake-worker {worker} {worker} 1 Review later\r".encode()),
             (b"Wake queued", b"\x11")],
            cwd=tmp_path, dimensions=(26, 92), line_input=False,
        )
        [queued] = list_wakes(journal, workspace, "parent")
        assert queued["state"] == "queued" and calls == []
        host.composer.set_text("/swarm on --accept-wakes")
        assert host.composer.submit()
        await wait_for(lambda: any("Wake delivered" in block.content for block in host.model.blocks), timeout=10)
        finished = read_wake(journal, workspace, "parent", queued["id"])
        assert finished["delivery"] == "delivered"
        assert len(calls) == 1 and calls[0].endswith("Review later")
    finally:
        host.app.stop(reason="test complete")
        await mounted
        await client.close()


@pytest.mark.parametrize("mode", ["automatic", "redirect", "sources"])
def test_real_cli_can_select_a_layered_council_preset_at_80_columns(tmp_path, monkeypatch, mode):
    import os
    import sys
    from pathlib import Path

    from wairu.cli.commands.council import recorded_councils, recorded_memo

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    user = tmp_path / ".config" / "wairu" / "config.toml"
    user.parent.mkdir(parents=True)
    user.write_text('[wairu.council.presets.review]\nrevision=1\n'
                    'seats=["reader=fixture/one","reviewer=fixture/two"]\n')
    cfg = tmp_path / "wairu.toml"
    cfg.write_text('[llmcore]\ndefault_provider="fixture"\ndefault_model="model"\n'
                   '[providers.fixture]\ntype="fixture"\ndefault_model="model"\n'
                   '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
                   f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
                   '[wairu.council.presets.review]\nrevision=2\nmax_rounds=2\n'
                   'facilitator="fixture/moderator"\n')
    def redirect():
        [row] = recorded_councils()
        boundary = recorded_memo(row["id"])["boundary"]
        return (f"/council review {row['id']} redirect --seal {boundary['seal_seq']} "
                f"--revision {boundary['brief_revision']} --question 'Stage first?' --reason 'Limit exposure'").encode()

    def revised_memo_ready():
        [row] = recorded_councils()
        return recorded_memo(row["id"]).get("brief_revision") == 2

    start = b'/council run --preset review --question "Ship?" --option A --option B --record'
    actions = []
    finish = b"Recommendation"
    if mode != "automatic":
        start += b" --review-between-rounds"
    if mode == "redirect":
        actions = [(b"Awaiting owner", redirect)]
        finish = revised_memo_ready
    if mode == "sources":
        pytest.importorskip("semantiscan.indexing.passages")
        import subprocess
        from wairu.sessions.council_sources import compare_sources
        def git(*args):
            subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", *args],
                           check=True, capture_output=True)
        git("init", "-q")
        source = tmp_path / "guide.txt"
        source.write_text("Use a staged release.\n")
        git("add", "guide.txt")
        git("commit", "-qm", "original")
        def inspect_move():
            source.write_text("New heading\nUse a staged release.\n")
            git("commit", "-qam", "move the passage")
            [row] = recorded_councils()
            return f"/council sources {row['id']} --allow-source guide.txt --show-passages".encode()
        def approve_move():
            [row] = recorded_councils()
            view = compare_sources(row["id"], "HEAD", ["guide.txt"], None)
            assert view["review_seats"] == ["reader"] and view["entries"][0]["status"] == "reanchored"
            return (f"/council review {row['id']} refresh --seal {view['seal_seq']} --revision 1 "
                    f"--comparison {view['comparison_sha256']} --allow-source guide.txt").encode()
        def refreshed():
            [row] = recorded_councils()
            return recorded_memo(row["id"]).get("publication") == "source-refresh"
        start += b" --cite reader=guide.txt:1-1"
        actions = [(b"Awaiting owner", inspect_move), (b"Seats needing review", approve_move)]
        finish = refreshed
    run_terminal_case(
        [sys.executable, str(Path(__file__).resolve()), "--config", str(cfg),
         "run", "--tui-backend", "avui", "--engine", "lite", "--provider", "fixture", "--model", "model"],
        {**os.environ, "TERM": "xterm-256color", "XDG_CONFIG_HOME": str(tmp_path / "config"),
         "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        [(b"Enter sends", b"/council presets review"),
         (b"5 model calls", start), *actions, (finish, b"/quit")],
        cwd=tmp_path, dimensions=(24, 80),
    )
    [row] = recorded_councils()
    memo = recorded_memo(row["id"])
    assert memo["preset"]["revision"] == 2 and memo["preset"]["max_model_calls"] == 5
    assert memo["recommendation"] == "A"
    if mode == "sources":
        assert memo["source_refresh"]["review_seats"] == ["reader"]
        assert memo["seats"][1]["carried_from"]["round"] == 1
    else:
        assert memo["facilitation"]["status"] == "published"
    if mode == "redirect":
        assert [(r["question"], r["brief_revision"]) for r in memo["rounds"]] == [("Ship?", 1), ("Stage first?", 2)]
        assert memo["owner_decision"]["reason"] == "Limit exposure"


def run_cli_with_fixture_provider():
    import shlex
    import sys

    from llmcore.providers.base import BaseProvider
    from llmcore.providers.manager import PROVIDER_MAP

    from wairu.cli.main import main

    class FixtureProvider(BaseProvider):
        default_model = "model"

        def __init__(self, config, log_raw_payloads=False):
            super().__init__(config, log_raw_payloads=log_raw_payloads)

        def get_name(self):
            return "fixture"

        async def get_models_details(self):
            return []

        def get_max_context_length(self, model=None):
            return 32_000

        def get_supported_parameters(self, model=None):
            return {"max_tokens": {}}

        async def count_tokens(self, text, model=None):
            return 1

        async def count_message_tokens(self, messages, model=None):
            return 20

        def extract_response_content(self, response):
            return response["message"]["content"]

        def extract_delta_content(self, chunk):
            raise NotImplementedError("The terminal fixture provides buffered replies.")

        async def chat_completion(self, context, model=None, stream=False, tools=None, tool_choice=None, **kwargs):
            assert not stream, "The terminal fixture provides buffered replies."
            if not tools and context[-1].role == "user" and context[-1].content.startswith("{"):
                brief = json.loads(context[-1].content)
                if "source_round" in brief:
                    reply = {"challenges": []}
                    if any("Add two fields" in (m.content or "") for m in context if m.role == "system"):
                        reply.update(
                            order=[row["seat"] for row in reversed(brief["previous_round"])],
                            reason="Hear the critic first.",
                        )
                else:
                    reply = {"choice": "A", "rationale": "Verified.", "strongest_objection": "Cost.",
                             "verification": "Measure the rollback."}
                return {"message": {"content": json.dumps(reply)}}
            if any(m.role == "user" and "Start verifier" in (m.content or "") for m in context):
                command = (
                    "import fcntl,time; from pathlib import Path; lock=open('verifier.lock','w'); "
                    "fcntl.flock(lock,fcntl.LOCK_EX); Path('verifier.ready').touch(); time.sleep(30)"
                )
                name, args = "run_command", {"command": shlex.join([sys.executable, "-c", command])}
            elif not any(m.role == "tool" for m in context):
                name, args = (
                    "patch_file",
                    {"path": "hello.txt", "old_string": "old text", "new_string": "new text"},
                )
            else:
                return {"message": {"content": "File updated"}}
            assert any(t.name == name for t in tools)
            return {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": name,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                }
            }

    PROVIDER_MAP["fixture"] = FixtureProvider
    main()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        run_cli_with_fixture_provider()
    else:
        asyncio.run(WairuAvui(ReviewSession()).run())


async def test_avui_can_stage_marked_swarm_findings_before_the_parent_turn_finishes(tmp_path, monkeypatch):
    from avui.runtime import Event

    from wairu.sessions import council_history
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.subagents import SubagentResult

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    journal = default_journal()
    previous_roster = SimpleNamespace(council_id="a" * 32)

    def latest_roster(_journal, workspace, selector, *, conversation):
        assert (workspace, selector, conversation) == (str(tmp_path), "latest", "parent")
        return previous_roster

    monkeypatch.setattr(council_history, "read_recorded_council_roster", latest_roster)
    batch = SwarmReceipts(journal, str(tmp_path), "parent")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "parent", "description": "Review changes",
        "items": ["First selected", "Still working", "Third selected"], "member_control": 1,
    })
    await batch.member_event(1, SubagentResult(ok=True, summary="First finding."))
    await batch.member_event(3, SubagentResult(ok=True, summary="Third finding."))
    release = asyncio.Event()

    class Session(ReviewSession):
        session_id = "parent"
        config_path = None
        _swarm = SimpleNamespace(active_batch_scope=lambda: (journal, str(tmp_path), batch.id))

        async def _chat(self, prompt):
            assert prompt == "Review the repository."
            await release.wait()
            self.ui.assistant_message("Review ready.")
            return True

    backend = HeadlessBackend(HeadlessConfig(Size(116, 28)))
    host = WairuAvui(Session(), backend)
    run = asyncio.create_task(host.run())

    def key(value, kind="key.pressed"):
        payload = {"text" if kind == "text" else "key": value}
        backend.push_event(Event(f"input.{kind}", source="test", payload=payload))

    try:
        await wait_for(lambda: host.composer.mounted)
        host.composer.set_text("Review the repository.")
        assert host.composer.submit()
        await wait_for(lambda: host.turn is not None and not host.turn.done())
        owner = host.turn
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text(f"/swarm watch {batch.id}")
        assert host.composer.submit()
        await wait_for(lambda: host.swarm_roster is not None)
        view = host.swarm_roster
        await wait_for(lambda: "Third selected" in backend.plain_text())
        assert view.graph.selected_node.task_id == batch.id
        first, second, third = (f"{batch.id}/{number}" for number in (1, 2, 3))
        key("Down")
        await wait_for(lambda: view.graph.selected_node.task_id == first)
        key("Space")
        await wait_for(lambda: view.graph.selected_task_ids == (first,))
        key("Down")
        await wait_for(lambda: view.graph.selected_node.task_id == second)
        key("Space")
        await wait_for(lambda: view.graph.selected_task_ids == (first, second))
        key("v", "text")
        await wait_for(lambda: "Mark only workers with completed findings" in view.status.text)
        key("Space")
        await wait_for(lambda: view.graph.selected_task_ids == (first,))
        key("Down")
        await wait_for(lambda: view.graph.selected_node.task_id == third)
        key("Space")
        await wait_for(lambda: view.graph.selected_task_ids == (first, third))

        await batch.member_event(2, None)
        await view._update()
        assert view.graph.selected_task_ids == (first, third)
        host.composer.set_text("Keep this unsent draft.")
        key("v", "text")
        await wait_for(lambda: "Save or clear the chat draft" in view.status.text)
        assert host.composer.value == "Keep this unsent draft."
        host.composer.set_text("")
        key("v", "text")
        await wait_for(lambda: host.swarm_roster is None)
        addresses = [view._selected_result(node) for node in (first, third)]
        command = "/council ask " + " ".join(
            f"--finding '{ref.batch}:{ref.ordinal}@{ref.generation}#{ref.receipt}'" for ref in addresses
        )
        assert host.composer.value == command
        assert host.turn is owner and host.picker is None
        assert host.composer.submit()
        await wait_for(lambda: not host.composer.submission_pending)
        assert host.composer.value == command and host.picker is None

        await batch.member_event(2, SubagentResult(ok=True, summary="Late finding excluded."))
        await batch.record("close", "batch.closed", {"state": "completed"})
        release.set()
        await wait_for(owner.done)
        assert host.composer.submit()
        await wait_for(lambda: host.picker is not None)
        assert host.picker.question == ""
        assert host.picker.recent_roster is previous_roster
        assert {row["summary"] for row in host.picker.finding_rows.values()} == {"First finding.", "Third finding."}
    finally:
        release.set()
        host.app.stop(reason="test complete")
        await run


async def test_swarm_search_stages_marked_pages_and_exact_council_findings(tmp_path, monkeypatch):
    from avui.runtime import Event

    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.subagents import SubagentResult

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("wairu.sessions.swarm_finding_search.FINDING_PAGE_SIZE", 2)
    journal = default_journal()

    async def finding(summary):
        batch = SwarmReceipts(journal, str(tmp_path), "parent")
        await batch.record("open", "batch.opened", {
            "version": 1, "session_id": "parent", "items": ["Review changes"], "description": "Review changes",
        })
        await batch.member_event(1, SubagentResult(ok=True, summary=summary))
        await batch.record("close", "batch.closed", {"state": "completed"})
        return batch

    older_page = "X" * 1800 + "Search evidence from the old generation."
    older = await finding(older_page)
    await finding("Search evidence to leave unselected.")
    latest = await finding("Search evidence from another batch.")

    class Session(ReviewSession):
        session_id = "parent"
        config_path = None
        _llmcore = object()

        async def _chat(self, prompt):
            pytest.fail("Selecting saved findings dispatched a chat request")

    backend = HeadlessBackend(HeadlessConfig(Size(90, 24)))
    host = WairuAvui(Session(), backend)
    run = asyncio.create_task(host.run())

    def key(value, kind="key.pressed"):
        payload = {"text" if kind == "text" else "key": value}
        host.surface.tree.router.dispatch_input(Event(f"input.{kind}", source="test", payload=payload))

    try:
        await wait_for(lambda: host.composer.mounted)
        host.composer.set_text("/swarm find search evidence")
        assert host.composer.submit()
        await wait_for(lambda: host.swarm_history is not None and host.inspection.done())
        view = host.swarm_history
        await wait_for(lambda: (
            bool(getattr(view, "keys", ())) and host.surface.tree.focused_widget is view.selection
            and view.selection.cursor_key in view.entries
        ))
        key("Space")
        await wait_for(lambda: len(view.marked) == 1)
        assert tuple(view.marked.values())[0].ref.batch == latest.id
        view.activate("older")
        await wait_for(lambda: view.load_task is None and view.before is not None)
        key("Space")
        await wait_for(lambda: len(view.marked) == 2)
        _, old_hit = view.marked.values()
        assert old_hit.ref.batch == older.id and old_hit.page == 2
        older.generation = 2
        await older.record("retry", "batch.resumed", {"ordinals": [1]})
        await older.member_event(1, SubagentResult(ok=True, summary="Search evidence from a replacement generation."))
        await older.record("close/2", "batch.closed", {"state": "completed"})

        host.composer.set_text("Keep this draft and use the evidence below.")
        key("v", "text")
        await wait_for(lambda: host.picker is not None)
        assert {row["summary"] for row in host.picker.finding_rows.values()} == {
            older_page, "Search evidence from another batch.",
        }
        assert host.picker.return_to == "swarm findings"
        host._close_picker(None)
        await wait_for(lambda: host.picker is None and host.inspection.done())
        assert host.swarm_history is view and len(view.marked) == 2
        key("a", "text")
        await wait_for(lambda: host.swarm_history is None)
        draft = host.composer.value
        assert draft.startswith("Keep this draft and use the evidence below.\n\n")
        assert f"receipt {old_hit.ref.receipt} · page 2/2" in draft
        assert "Search evidence from the old generation." in draft and "Search evidence from another batch." in draft
        assert "leave unselected" not in draft and "replacement generation" not in draft and "X" * 1800 not in draft
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_swarm_owner_only_finding_stays_out_of_chat_drafts(tmp_path, monkeypatch):
    from avui.runtime import Event

    from wairu.sessions import swarm_view
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_assignments import read_worker_assignment
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.subagents import SubagentResult
    from wairu.tui.swarm_assignment_view import SwarmAssignmentView

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    journal = default_journal()
    batch = SwarmReceipts(journal, str(tmp_path), "parent")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "parent", "items": ["Review storage", "Review parser"],
        "description": "Review changes",
    })
    await batch.member_event(1, SubagentResult(ok=True, summary="Private storage finding."))
    await batch.member_event(2, SubagentResult(ok=True, summary="Shared parser finding."))
    await batch.record("close", "batch.closed", {"state": "completed"})
    read_swarm = swarm_view.read_swarm

    def read_with_audience(*args, **kwargs):
        report = read_swarm(*args, **kwargs)
        report["members"][0]["results_audience"] = "owner"
        return report

    monkeypatch.setattr(swarm_view, "read_swarm", read_with_audience)

    class Session(ReviewSession):
        session_id = "parent"
        _llmcore = object()

        async def _chat(self, prompt):
            pytest.fail("Inspecting a saved result sent a model request")

    backend = HeadlessBackend(HeadlessConfig(Size(110, 26)))
    host = WairuAvui(Session(), backend)
    run = asyncio.create_task(host.run())

    def key(text):
        host.surface.tree.router.dispatch_input(Event("input.text", source="test", payload={"text": text}))

    try:
        await wait_for(lambda: host.composer.mounted)
        host.composer.set_text("/swarm find private storage finding")
        assert host.composer.submit()
        await wait_for(lambda: host.swarm_history is not None and host.inspection.done())
        history = host.swarm_history
        await wait_for(lambda: host.surface.tree.focused_widget is history.selection and history.selection.cursor_key)
        host.composer.set_text("Keep the existing draft.")
        existing = host.composer.value
        key("a")
        await wait_for(lambda: "Owner-only findings" in history.hint.text)
        assert host.composer.value == existing and host.swarm_history is history

        assert history.selection.activate_cursor()
        await wait_for(lambda: host.swarm_roster is not None and host.swarm_roster.result_view is not None)
        roster = host.swarm_roster
        private = roster.result_view.page
        assert private.owner_only and "Private storage finding." in private.display_text
        assert "a Draft page" not in roster.result_view.hint.text and not roster.result_view.review
        key("a")
        await wait_for(lambda: "Owner-only findings" in roster.result_view.hint.text)
        assert host.composer.value == existing

        host._leave_roster_for_chat(roster)
        host.composer.set_text(f"/swarm compare {batch.id} 2 1")
        assert host.composer.submit()
        await wait_for(lambda: host.swarm_comparison is not None and host.inspection.done())
        comparison = host.swarm_comparison
        first, second = comparison.reports
        assert not first.page.owner_only and second.page.owner_only
        assert "a draft both" not in comparison.hint.text
        host.composer.set_text(existing)
        await wait_for(lambda: comparison.key_handlers and host.surface.tree.focused_widget is comparison.focus)
        key("a")
        await wait_for(lambda: "Owner-only findings" in comparison.hint.text)
        assert host.composer.value == existing
        host._close_swarm_comparison(comparison)

        host.composer.set_text("/swarm find shared parser finding")
        assert host.composer.submit()
        await wait_for(lambda: host.swarm_history is not None and host.inspection.done())
        key("a")
        await wait_for(lambda: host.swarm_history is None)
        assert "Shared parser finding." in host.composer.value and "Private storage finding." not in host.composer.value

        assignment = read_worker_assignment(journal, str(tmp_path), batch.id, 1)
        assignment_view = SwarmAssignmentView(assignment, 1, lambda _: None, finding=private)
        assert assignment_view.quotes() == (assignment.quote(1),)
        assert host.turn is None
    finally:
        host.app.stop(reason="test complete")
        await run


async def test_council_finding_opens_and_grants_reads_from_its_exact_generation(tmp_path, monkeypatch):
    from wairu.plugins.text_edits import file_revision
    from wairu.sessions.council import Seat
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_reads import confirm_reads, prepare_reads
    from wairu.tui import council_picker

    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr(council_picker, "default_journal", lambda: journal)
    batch = "a" * 32
    bound = {"stream": batch, "workspace": str(tmp_path), "parent": "owner", "category": "swarm"}

    def record(tail, command, kind, body):
        return journal.append(**bound, expected_tail=tail, command=command, kind=kind, body=body)

    def prepare(member, generation, filename, *, delivered=True):
        path = tmp_path / filename
        path.write_text(f"{filename}\n")
        inbox = SimpleNamespace(journal=journal, workspace=str(tmp_path), parent="owner", batch=batch,
                                member=member, generation=generation)
        page = {"path": str(path), "offset": 1, "lines": [f"1|{filename}"], "revision": file_revision(path)}
        result = {"tool_name": "read_file_lines", "success": True, "call_id": filename, "result": page}
        records = prepare_reads(inbox, "session", "request", [result], [
            SimpleNamespace(id=filename, content=json.dumps(page)),
        ])
        [receipt] = records[filename]
        if delivered:
            observed = SimpleNamespace(message_id=filename, request_id="request", call_id=filename,
                                       content_sha256=receipt["feedback_sha256"])
            confirm_reads(inbox, records, [observed], "response", {"provider": "fixture", "model": "reader"})
        return receipt["id"]

    tail = record(0, "open", "batch.opened", {"generation": 1, "steering": 1})
    tail = record(tail, "1:start-1", "member.started", {"ordinal": 1})
    tail = record(tail, "1:start-2", "member.started", {"ordinal": 2})
    original = prepare(1, 1, "original.txt")
    prepare(1, 1, "undelivered.txt", delivered=False)
    prepare(2, 1, "sibling.txt")
    tail = record(tail, "resume", "batch.resumed", {"generation": 2, "steering": 1})
    record(tail, "2:start-1", "member.started", {"ordinal": 1})
    prepare(1, 2, "retry.txt")

    picker = council_picker.CouncilPicker(ReviewSession(), {}, lambda _: None, read_batch=batch, saved_findings={
        "1@1": {"id": f"{batch}/1@1", "generation": 1, "state": "completed", "summary": "Original finding."},
    })
    picker.read_batch = "another-batch"
    picker.seats = [Seat.from_spec("reader=fixture/model"), Seat.from_spec("critic=fixture/model")]

    def choices():
        return [picker.list.model.at(index)["label"] for index in range(len(picker.list.actions))]

    def select(label):
        picker.list.move_cursor_edge(False)
        picker.list.move_cursor(choices().index(label))
        assert picker.list.activate_cursor()

    picker.open_finding("1@1")
    select("Browse confirmed reads")
    await picker.pending
    [entry] = [label for label in choices() if label.startswith("#")]
    assert "original.txt" in entry
    select(entry)
    await picker.pending
    select("Grant to reader")
    assert picker.cite_reads == [f"reader={batch}/{original}"]
    select("Back to reads")
    await picker.pending
    select("Back to finding")
    assert "Remove finding" in choices() and picker.read_batch == "another-batch"


@pytest.mark.parametrize(("change_preset", "directed"), [(False, False), (True, False), (False, True)],
                         ids=["original", "changed-after-preview", "facilitator-order"])
def test_keyboard_council_picker_runs_exact_preset_and_returns_to_chat(tmp_path, monkeypatch, change_preset, directed):
    import os
    import sys
    from pathlib import Path

    from wairu.cli.commands.council import recorded_councils, recorded_memo

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = tmp_path / "wairu.toml"
    cfg.write_text(
        '[llmcore]\ndefault_provider="fixture"\ndefault_model="model"\n'
        '[providers.fixture]\ntype="fixture"\ndefault_model="model"\n'
        '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
        f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
        '[wairu.council.presets.pair]\nrevision=2\nseats=["reader=fixture/one","critic=fixture/two"]\n'
        + ('max_rounds=2\nfacilitator="fixture/mod"\norder="facilitator"\n' if directed else "")
    )
    down = b"\x1b[B"
    def start_vote():
        assert recorded_councils() == []
        if change_preset:
            cfg.write_text(cfg.read_text().replace("revision=2", "revision=3").replace("fixture/two", "fixture/three"))
        return down + b"\r"

    def choose_again():
        assert recorded_councils() == []
        return b"\r"

    after_preview = [(b"Start recorded vote", start_vote)]
    if change_preset:
        after_preview.extend([
            (b"changed since inspection", choose_again),
            (b"brief", down * 5 + b"\r"),
            (b"Start recorded vote", down + b"\r"),
        ])
    run_terminal_case(
        [sys.executable, str(Path(__file__).resolve()), "--config", str(cfg),
         "run", "--tui-backend", "avui", "--engine", "lite", "--provider", "fixture", "--model", "model"],
        {**os.environ, "TERM": "xterm-256color", "XDG_CONFIG_HOME": str(tmp_path / "config")},
        [(b"Enter sends", b"/council\r"), (b"Preset", b"\r"), (b"brief", b"\r"),
         (b"Decision question", b"Ship the parser?\r"), (b"brief", down + b"\r"),
         (b"option", b"A\r"), (b"brief", down * 2 + b"\r"),
         (b"option", b"B\r"), (b"brief", down * (6 if directed else 5) + b"\r"),
         *after_preview, (b"Recommendation", b"/quit\r")],
        cwd=tmp_path, dimensions=(24, 80), line_input=False,
    )
    [row] = recorded_councils()
    memo = recorded_memo(row["id"])
    assert memo["question"] == "Ship the parser?" and memo["recommendation"] == "A"
    assert memo["preset"]["name"] == "pair" and memo["preset"]["revision"] == (3 if change_preset else 2)
    assert memo["roster_preview"]["one_attempt_total_nusd"] is None
    assert memo["roster_preview"]["seats"][1]["model"] == ("three" if change_preset else "two")
    if directed:
        assert memo["order"] == "facilitator"
        assert memo["voting_order"] == {"seats": ["critic", "reader"], "source": "facilitator", "reason": "Hear the critic first."}


@pytest.mark.parametrize("change_source, workspace", [(False, False), (True, False), (True, True)],
                         ids=["original", "git-changed", "workspace-changed"])
def test_council_evidence_preview_stages_a_pinned_run_in_avui(tmp_path, monkeypatch, change_source, workspace):
    import os
    import subprocess
    import sys

    from wairu.cli.commands.council import recorded_councils, recorded_memo

    pytest.importorskip("semantiscan.indexing.passages")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))

    def git(*args):
        return subprocess.check_output(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args], text=True).strip()

    git("init", "-q")
    source = Path("decision notes.md")
    source.write_text("Version one\n")
    git("add", str(source))
    git("commit", "-qm", "Original passage")
    question = "Ship the parser?\nThe brief mentions --preview-roster and quotes 'one'."
    Path("brief.md").write_text(question)
    cfg = tmp_path / "wairu.toml"
    cfg.write_text(
        '[llmcore]\ndefault_provider="fixture"\ndefault_model="model"\n'
        '[providers.fixture]\ntype="fixture"\ndefault_model="model"\n'
        '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
        f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
        '[wairu.council.presets.pair]\nrevision=2\nseats=["reader=fixture/one","critic=fixture/two"]\n'
    )
    preview = (b'/council run --question-file brief.md --preset pair --option A --option B '
               b'--cite="reader=decision notes.md:1-1" --preview-roster')
    preview += b" --source-workspace\r" if workspace else b"\r"
    updated = "Version two with logs\n"

    def send_pinned_draft():
        assert recorded_councils() == []
        if change_source:
            source.write_text(updated)
            if not workspace:
                git("commit", "-qam", "Changed passage")
        else:
            Path("brief.md").write_text("This replacement must not enter the run.")
        return b"\r"

    actions = [(b"Enter sends", preview), (b"Pinned council draft ready", send_pinned_draft)]
    if change_source:
        def preview_again():
            assert recorded_councils() == []
            return preview

        span = f"bytes [0, {len(updated)})".encode()
        actions += [(b"evidence changed since preview", preview_again), (span, b"\r")]
    run_terminal_case(
        [sys.executable, str(Path(__file__).resolve()), "--config", str(cfg),
         "run", "--tui-backend", "avui", "--engine", "lite", "--provider", "fixture", "--model", "model"],
        {**os.environ, "TERM": "xterm-256color", "XDG_CONFIG_HOME": str(tmp_path / "config")},
        [*actions, (b"Recommendation", b"/quit\r")],
        cwd=tmp_path, dimensions=(24, 80), line_input=False,
    )
    [row] = recorded_councils()
    memo = recorded_memo(row["id"])
    assert memo["question"] == question and memo["recommendation"] == "A"
    assert memo["source_commit"] == (None if workspace else git("rev-parse", "HEAD"))
    assert memo.get("source_workspace", False) == workspace
    reader, critic = memo["seats"]
    assert len(reader["source_delivery"]["entries"]) == 1 and not critic["source_delivery"]["entries"]


@pytest.mark.parametrize("mixed", [False, True], ids=["git", "mixed"])
async def test_council_evidence_keeps_claim_on_resize_and_only_drafts_refresh(monkeypatch, mixed):
    from avui.layout import Axis

    from wairu.cli.commands import council

    args = ["review", "recorded", "refresh", "--against", "1234"]
    passage = {"source": "rules.md", "start": 0, "end": 16, "text": "Keep café rules."}
    row = {"seat": "reader", "field": "rationale", "ballot_status": "voted", "needs_review": True,
           "entry_status": "replaced", "claim_status": "changed", "entry_id": "entry",
           "quote": {"text": "café", "start": 5, "end": 10},
           "in_successor": False, "statement": "Keep the old rule.",
           "original": passage, "proposed": {**passage, "text": "Allow tea instead.\x1b"}}
    withdrawn = {k: row[k] for k in ("seat", "field", "ballot_status", "needs_review", "entry_id")}
    withdrawn.update(entry_status="withdrawn", claim_status="withdrawn")
    snapshot = {"round": 1, "seal_seq": 12, "rows": [row, withdrawn], "refresh_arguments": args,
                "original_commit": "abcd", "compared_commit": "1234", "comparison_sha256": "digest"}
    calls = []
    index_id = "1" * 64
    command = "/council inspect recorded --allow-source rules.md"
    if mixed:
        command = "/council inspect recorded --allow-source git:rules.md --against-index " + index_id
        args.extend(["--against-index", index_id])
        args.extend(["--allow-source", "git:rules.md"])
        row["origin"] = "git"
        withdrawn["origin"] = "index"
        snapshot.update(
            mixed_sources=True, original_index={"id": "2" * 64, "seal_scope": "api-custody"},
            compared_index={"id": index_id, "seal_scope": "api-custody"},
        )

    fixture_config = Path("trusted-council.toml")

    def load(council_id, against, allow_source, number, replace, *,
             recorded_only, sealed_sources, against_index, config_path, stop):
        assert not stop.is_set()
        assert not sealed_sources
        assert config_path == fixture_config
        calls.append((council_id, against, allow_source, number, replace, recorded_only, against_index))
        return snapshot

    monkeypatch.setattr(council, "inspect_sources", load)
    backend = HeadlessBackend(HeadlessConfig(Size(92, 28)))
    entered = asyncio.Event()
    release = asyncio.Event()

    class Session(ReviewSession):
        async def _chat(self, prompt):
            assert prompt == "A separate turn"
            entered.set()
            await release.wait()
            self.ui.assistant_message("Response arrived during evidence inspection.")

    session = Session()
    session.config_path = fixture_config
    host = WairuAvui(session, backend)
    mounted = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        host.composer.set_text("A separate turn")
        assert host.composer.submit()
        await asyncio.wait_for(entered.wait(), 3)
        active = host.turn
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text(command)
        assert host.composer.submit()
        await wait_for(lambda: "⟦café⟧" in backend.plain_text() and "Allow tea" in backend.plain_text())
        assert "Allow tea instead.\\x1b" in backend.plain_text()
        if mixed:
            assert "Git and index" in backend.plain_text()
        view = host.evidence
        assert view.panes.axis is Axis.HORIZONTAL and view.selected == 0
        assert view.original.arranged_rect.origin.y == view.proposed.arranged_rect.origin.y
        backend.resize(Size(58, 24))
        await wait_for(lambda: view.panes.axis is Axis.VERTICAL)
        assert view.selected == 0
        assert view.original.arranged_rect.origin.y < view.proposed.arranged_rect.origin.y
        release.set()
        await asyncio.wait_for(active, 3)
        assert host.evidence is view and view.selected == 0
        assert view.selection.move_cursor(1)
        assert view.selection.activate_cursor()
        await wait_for(lambda: "outside the comparison grants" in backend.plain_text())
        assert "café" not in backend.plain_text() and "Allow tea" not in backend.plain_text()
        assert view.selection.move_cursor(1)
        assert view.selection.activate_cursor()
        await wait_for(lambda: host.evidence is None and host.composer.value.startswith("/council review"))
        assert host.composer.value == "/council " + " ".join(args)
        assert host.turn is active
        assert any("Response arrived" in block.content for block in host.model.blocks)
        selected = ["git:rules.md"] if mixed else ["rules.md"]
        assert calls == [("recorded", "HEAD", selected, None, [], False, index_id if mixed else None)]
    finally:
        host.app.stop(reason="test complete")
        await mounted


async def test_competing_claims_use_the_same_grants_after_keyboard_selection_and_resize(monkeypatch):
    from avui.layout import Axis
    from avui.runtime import Event

    from wairu.cli.commands import council

    git_text = "Keep café."
    index_text = "Use tea." + "\nIndex context" * 20 + "\n\x1b[2J"

    def make_row(seat, origin, text, quote, stance):
        encoded = text.encode()
        start = encoded.index(quote.encode())
        passage = {
            "source": "rules.md", "revision": origin + "-revision",
            "start": 0, "end": len(encoded), "text": text,
        }
        if origin == "index":
            passage.update(chunk_id="private-chunk", selection_sha256="private-selection")
        return {
            "seat": seat, "origin": origin, "field": "rationale",
            "entry_id": origin, "claim_id": origin, "claim_status": "recorded",
            "needs_review": False, "ballot_status": "voted", "entry_status": "recorded",
            "original": passage, "stance": stance, "statement": text.splitlines()[0],
            "quote": {"text": quote, "start": start, "end": start + len(quote.encode())},
            "in_successor": False,
        }

    git = make_row("reader", "git", git_text, "café", "A")
    indexed = make_row("critic", "index", index_text, "tea", "B")
    withheld = {
        key: value for key, value in indexed.items()
        if key not in {"original", "quote", "stance", "statement"}
    }
    withheld.update(entry_status="withdrawn", claim_status="withdrawn")
    opened = []

    def load(council_id, against, allow_source, number, replace, *,
             recorded_only, sealed_sources, against_index, config_path, stop):
        assert not sealed_sources
        opened.append(tuple(allow_source))
        return {
            "round": 1, "seal_seq": 9, "rows": [git, indexed if "index:rules.md" in allow_source else withheld],
            "refresh_arguments": None, "recorded_only": True, "mixed_sources": True,
            "original_commit": "git-revision", "comparison_sha256": None,
            "original_index": {"id": "private-registration", "seal_scope": "api-custody"},
        }

    monkeypatch.setattr(council, "inspect_sources", load)
    backend = HeadlessBackend(HeadlessConfig(Size(96, 26)))
    host = WairuAvui(ReviewSession(), backend)
    mounted = asyncio.create_task(host.run())

    async def open_evidence(flags):
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text("/council inspect sealed --recorded --allow-source git:rules.md " + flags)
        assert host.composer.submit()
        await wait_for(lambda: host.evidence is not None)
        return host.evidence

    def input_event(kind, **payload):
        # Dispatch through the mounted router without depending on headless poll cadence.
        host.surface.tree.router.dispatch_input(Event(kind, source="backend:headless", payload=payload))

    def press(key):
        input_event("input.key.pressed", key=key)

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        paired = await open_evidence("--allow-source index:rules.md")
        assert paired.claim_pair is None
        await wait_for(lambda: "Space pin/clear" in backend.plain_text())
        assert host.surface.tree.focused_widget is paired.selection
        assert paired.selection.cursor_key == 0
        input_event("input.text", text=" ")
        await wait_for(lambda: paired.pinned_claim == "git")
        press("Down")
        await wait_for(lambda: paired.selection.cursor_key == 1)
        press("Enter")
        await wait_for(lambda: paired.claim_pair == ("git", "index") and "Quote [4, 7) · tea" in backend.plain_text())
        assert "reader · Rationale · A" in backend.plain_text()
        assert "critic · Rationale · B" in backend.plain_text()
        assert paired.panes.axis is Axis.HORIZONTAL
        host.surface.tree.focus_manager.request_focus(paired.counterpart, "scroll-claim")
        paired.counterpart.scroll_document(True)
        assert paired.counterpart.scroll_line > paired.original.scroll_line
        backend.resize(Size(58, 24))
        await wait_for(lambda: paired.panes.axis is Axis.VERTICAL)
        assert host.surface.tree.focused_widget is paired.counterpart
        assert paired.claim_pair == ("git", "index")
        assert paired.original.arranged_rect.origin.y < paired.counterpart.arranged_rect.origin.y
        # Return through the list, then reopen the archived seal under narrower grants.
        host.surface.tree.focus_manager.request_focus(paired.selection, "select-claim")
        assert paired.selection.move_cursor_edge(True)
        assert paired.selection.activate_cursor()
        await wait_for(lambda: host.evidence is None)
        narrowed = await open_evidence("--claim index --claim git")
        await wait_for(lambda: narrowed.claim_pair == ("index", "git") and "withdrawn" in backend.plain_text())
        assert narrowed.pinned_claim == "index"
        assert "café" in backend.plain_text() and "Use tea" not in backend.plain_text()
        assert "private-chunk" not in backend.plain_text() and "private-registration" not in backend.plain_text()
        assert opened == [("git:rules.md", "index:rules.md"), ("git:rules.md",)]
    finally:
        host.app.stop(reason="test complete")
        await mounted
