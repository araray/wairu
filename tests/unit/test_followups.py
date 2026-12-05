from base64 import b64decode
from types import SimpleNamespace
from uuid import uuid4

import pytest

from wairu.repl.session import REPLSession
from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn
from wairu.sessions.followups import ConversationFollowups, StaleFollowup, bind_followup
from wairu.sessions.handoff_images import read_draft_image
from wairu.sessions.journal import JournalConflict, SessionJournal


def test_explicit_pause_survives_an_empty_queue_and_a_restart(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    queue = ConversationFollowups(journal, workspace, "owner")
    assert queue.update("pause", hold=False) == [] and not queue.held()
    assert queue.update("pause") == [] and queue.held()

    reopened = ConversationFollowups(SessionJournal(journal.path.parent), workspace, "owner")
    other = ConversationFollowups(journal, workspace, "other")
    assert reopened.held() and not other.held()
    with pytest.raises(ValueError, match="Enter a chat prompt"):
        reopened.add(uuid4().hex, "/quit")
    [first] = reopened.add(uuid4().hex, "Inspect the checkout")
    assert first.state == "paused"
    assert reopened.update("remove", first.turn_id) == [] and reopened.held()
    [second] = reopened.add(uuid4().hex, "Review the next changes")
    assert second.state == "paused"
    [resumed] = queue.update("resume")
    assert resumed.turn_id == second.turn_id and resumed.state == "queued" and not reopened.held()


def test_followup_snapshot_fences_changes_from_another_terminal(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    queue = ConversationFollowups(journal, str(tmp_path), "owner")
    peer = ConversationFollowups(SessionJournal(journal.path.parent), str(tmp_path), "owner")
    empty = queue.snapshot()
    peer.update("pause")
    with pytest.raises(JournalConflict, match="queue changed"):
        queue.update("resume", expected=empty)
    assert queue.snapshot().paused
    peer.update("resume")
    queue.add(uuid4().hex, "Review the original diff")
    first, second = queue.add(uuid4().hex, "Run the verifier")
    reviewed = queue.snapshot()
    assert reviewed.entries == (first, second) and not reviewed.paused
    peer.update("move", second.turn_id, 1)
    with pytest.raises(JournalConflict, match="queue changed"):
        queue.update("remove", first.turn_id, expected=reviewed)
    assert queue.entries() == [second, first]
    assert queue.update("remove", first.turn_id, expected=queue.snapshot()) == [second]


async def test_followups_claim_the_exact_fifo_head_at_native_admission(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    queue = ConversationFollowups(journal, workspace, "owner")
    origin = CodingReceipts(journal, workspace, parent="owner")
    await origin.open_interactive(llmcore_session_id="owner", display_prompt="First turn")
    first_id, second_id = uuid4().hex, uuid4().hex
    [first] = queue.add(first_id, "Exact follow-up\nwith whitespace  ")
    assert queue.add(first_id, first.text) == [first]
    with pytest.raises(JournalConflict, match="already bound"):
        queue.add(first_id, "A different prompt")
    assert ConversationFollowups(journal, workspace, "other").entries() == []
    assert ConversationFollowups(journal, workspace + "/other", "owner").entries() == []
    _, second = queue.add(second_id, "Later follow-up")

    async def admit(entry):
        turn = CodingReceipts(journal, workspace, entry.turn_id, parent="owner")
        await turn.open_interactive(submission=entry, llmcore_session_id="owner", display_prompt=entry.text)
        return turn

    with pytest.raises(UnsettledTurn, match="Resume the pending recorded turn"):
        await admit(first)
    assert queue.entries() == [first, second]
    await origin.add("turn.closed", "", response="Complete")
    with pytest.raises(JournalConflict, match="no longer first"):
        await admit(second)
    assert [entry.state for entry in queue.update("pause")] == ["paused", "paused"]
    with pytest.raises(JournalConflict, match="was paused"):
        await admit(first)
    assert queue.update("resume") == [first, second]
    with pytest.raises(RuntimeError, match="kill before opening"):
        with journal.transaction(write=True) as db:
            bind_followup(db, workspace, "owner", first.turn_id, first.text, first)
            raise RuntimeError("kill before opening")
    assert queue.entries() == [first, second]
    turn = await admit(first)
    assert turn.id == first_id and turn.opened["display_prompt"] == first.text
    assert queue.add(first_id, first.text) == [second]
    assert queue.update("remove", second_id[:8]) == []
    assert queue.add(second_id, second.text) == []
    with journal.transaction() as db:
        rows = db.execute("SELECT state,text FROM coding_followups ORDER BY position").fetchall()
        assert list(map(tuple, rows)) == [("admitted", None), ("removed", None)]


async def test_followup_admission_must_claim_the_exact_images(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    queue = ConversationFollowups(journal, str(tmp_path), "owner")
    prompt = "Review the screenshot"
    image = {"data": "YWJj", "media_type": "image/png"}
    other = {"data": "ZGVm", "media_type": "image/png"}
    turn_id = uuid4().hex
    [entry] = queue.add(turn_id, prompt, [image])
    assert entry.image_count == 1 and queue.images_for(entry) == [image]
    assert queue.add(turn_id, prompt, [image]) == [entry]
    with pytest.raises(JournalConflict, match="already bound"):
        queue.add(turn_id, prompt, [other])

    async def admit(options):
        turn = CodingReceipts(journal, str(tmp_path), turn_id, parent="owner")
        await turn.open_interactive(
            submission=entry, llmcore_session_id="owner", display_prompt=prompt, options=options,
        )
        return turn

    with pytest.raises(JournalConflict, match="requires its admitted images"):
        await admit({"attachments": [image]})
    with pytest.raises(JournalConflict, match="archived submission"):
        await admit({"attachments": [other], "require_attachments": True})
    assert queue.images_for(entry) == [image]

    opened = await admit({"attachments": [image], "require_attachments": True})
    assert opened.opened["options"]["attachments"] == [image]
    assert not queue.entries()
    assert not queue.add(turn_id, prompt, [image])
    [discarded] = queue.add(uuid4().hex, prompt, [other])
    queue.update("remove", discarded.turn_id)
    with journal.transaction() as db:
        assert db.execute("SELECT count(*) FROM coding_followup_images").fetchone()[0] == 0


async def test_followup_edits_and_moves_keep_identity_scope_and_image_bytes(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    queue = ConversationFollowups(journal, workspace, "owner")
    other = ConversationFollowups(journal, workspace, "other")
    image = {"data": "YWJj", "media_type": "image/png"}
    [first] = queue.add(uuid4().hex, "First prompt")
    [foreign] = other.add(uuid4().hex, "Other conversation")
    _, second = queue.add(uuid4().hex, "Look at this image", [image])
    assert queue.update("move", second.turn_id[:8], 1) == [second, first]
    assert other.entries() == [foreign]
    with pytest.raises(StaleFollowup, match="no longer ready"):
        queue.images_for(first)
    assert queue.images_for(second) == [image]

    text = "Look at this IMAGE\nCompare the two lines.  "
    edited, next_ = queue.edit(second, text)
    assert (edited.turn_id, edited.text, edited.image_count, next_) == (second.turn_id, text, 1, first)
    reopened = ConversationFollowups(SessionJournal(journal.path.parent), workspace, "owner")
    assert reopened.entries() == [edited, first] and reopened.images_for(edited) == [image]
    with pytest.raises(JournalConflict, match="queued prompt changed"):
        reopened.edit(second, "Stale operator edit")
    with pytest.raises(ValueError, match="Enter a chat prompt"):
        queue.update("edit", first.turn_id, "/quit")
    with pytest.raises(ValueError, match="position from 1 to 2"):
        queue.update("move", first.turn_id, 3)

    turn = CodingReceipts(journal, workspace, edited.turn_id, parent="owner")
    options = {"attachments": [image], "require_attachments": True}
    with pytest.raises(StaleFollowup):
        await turn.open_interactive(submission=second, llmcore_session_id="owner", display_prompt=second.text, options=options)
    await turn.open_interactive(submission=edited, llmcore_session_id="owner", display_prompt=text, options=options)
    assert turn.opened["display_prompt"] == text and turn.opened["options"]["attachments"] == [image]
    assert queue.entries() == [first] and other.entries() == [foreign]


def test_draft_image_uses_the_file_content_instead_of_its_extension(tmp_path):
    misleading = tmp_path / "screenshot.png"
    misleading.write_text("Text with an image extension")
    with pytest.raises(ValueError, match="PNG, JPEG, GIF or WebP"):
        read_draft_image(misleading)
    path = tmp_path / "screenshot"
    encoded = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
    path.write_bytes(b64decode(encoded))
    assert read_draft_image(path) == {"media_type": "image/gif", "data": encoded}


@pytest.mark.parametrize("recorded", [False, True], ids=["live", "recorded"])
async def test_waiting_followups_fence_an_in_place_history_switch(tmp_path, monkeypatch, recorded):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / ".local/share"))
    session = REPLSession(session_id="first", record_turns=recorded)
    session._session_dir.mkdir(parents=True, exist_ok=True)
    if recorded:
        session.recorded_followup_queue().add(uuid4().hex, "Prompt for the original conversation")
    else:
        session.attach_ui(SimpleNamespace(has_waiting_followups=True))

    with pytest.raises(ValueError, match="belong to this conversation"):
        await session.resume_llmcore_session("another-history")
    assert session.llmcore_session_id == "first"

    from wairu.sessions.session_history import SessionSelection

    selected = SessionSelection("second", "latest-turn")
    if recorded:
        session.select_conversation(selected)
        assert session.session_selection == selected
        await session.start_fresh_conversation()
        assert session.fresh_conversation.previous_session == "first"
        assert session.recorded_followup_queue().entries()[0].text == "Prompt for the original conversation"
    else:
        with pytest.raises(ValueError, match="Unrecorded queued prompts"):
            session.select_conversation(selected)
        assert session.session_selection is None
        with pytest.raises(ValueError, match="Unrecorded queued prompts"):
            await session.start_fresh_conversation()
        assert session.fresh_conversation is None
