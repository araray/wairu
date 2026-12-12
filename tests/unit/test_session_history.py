import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.session_history import (
    browse_sessions,
    has_pending_workspace_conversation,
    read_session_title,
    recorded_display_turns,
    set_session_title,
    show_session,
    workspace_conversation_status,
)
from wairu.sessions.turn_steering import bind_steering, queue_steering


def add_turn(journal, parent, prompt, response=None, *, workspace="/repo", archived=False, native_id=None,
             tool_texts=(), steering=None):
    ident = uuid4().hex
    args = {"stream": ident, "workspace": workspace, "parent": parent, "category": "coding"}
    journal.append(**args, expected_tail=0, command="open", kind="turn.opened", body={
        "parent_session": parent, "display_prompt": prompt, "prompt": "private assembly marker",
        **({"llmcore_session_id": native_id} if native_id else {}),
        **({"attached_steering": True} if steering is not None else {}),
    })
    tail = 1
    if steering is not None:
        message = {"command_id": uuid4().hex, "text": steering}
        queue_steering(journal, workspace, ident, message["command_id"], tail, steering)
        receipts = SimpleNamespace(workspace=workspace, id=ident, tail=tail)
        journal.append(**args, expected_tail=tail, command="steer-start", kind="attempt.started",
                       body={"step": 0, "steering": [message]},
                       before_insert=lambda db: bind_steering(db, receipts, 0, [message]))
        journal.append(**args, expected_tail=tail + 1, command="steer-done", kind="attempt.settled", body={"step": 0})
        tail += 2
    for step, text in enumerate(tool_texts):
        step += int(steering is not None)
        journal.append(**args, expected_tail=tail, command=f"start-{step}", kind="attempt.started", body={
            "step": step, **({"steering": []} if steering is not None else {}),
        })
        journal.append(**args, expected_tail=tail + 1, command=f"settle-{step}", kind="attempt.reconciled", body={
            "step": step, "attempt_sequence": tail + 1, "stream_finish_reason": "tool_calls",
            "text": text, "calls": [{"arguments": "private tool arguments"}],
        })
        tail += 2
    if archived or response is not None:
        journal.append(**args, expected_tail=tail, command="end", kind="turn.archived" if archived else "turn.closed",
                       body={"response": response, **({"session_id": native_id} if native_id else {})})
    return ident


@pytest.mark.asyncio
async def test_workspace_status_reports_pending_recovery_in_cli_and_chat(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.repl.usage_stats import status_rows

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    runner = CliRunner()

    def cli_status():
        result = runner.invoke(app, ["status", "--workspace", "--json"])
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)

    empty = cli_status()
    assert empty["conversations"] == 0 and empty["headless"]["turns"] == 0
    assert not journal.path.exists()
    workspace = str(tmp_path.resolve())
    pending = add_turn(journal, "older", "Private pending prompt", workspace=workspace)
    add_turn(journal, "foreign", "Another checkout", workspace="/elsewhere")
    add_turn(journal, "newer", "Private settled prompt", "Private answer", workspace=workspace)
    latest = add_turn(journal, "newer", "Another turn", "Another answer", workspace=workspace)
    report = cli_status()
    assert report["conversations"] == 2 and report["pending_conversations"] == 1
    assert report["latest"]["latest_turn_id"] == latest
    assert report["latest_pending"]["resume_turn_id"] == pending
    assert "Private" not in str(report)
    rows = dict(await status_rows(None, "workspace"))
    assert rows["Recorded conversations"] == "2"
    assert rows["Reopen pending turn"] == f"wairu run --resume-turn {pending}"


@pytest.mark.asyncio
async def test_workspace_headless_status_counts_the_queue_and_shows_the_latest_completion(tmp_path):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.turn_cancellation import cancel_headless_turn

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)

    async def open_turn(directory=workspace):
        turn = CodingReceipts(journal, directory)
        await turn.add("turn.opened", "", version=2, prompt="Private status fixture", binding="profile",
                       headless_cancellation=True)
        return turn

    pending = [await open_turn() for _ in range(6)]
    cancelled = await open_turn()
    await cancel_headless_turn(journal, workspace, cancelled.id, uuid4().hex, cancelled.tail)
    latest = await open_turn()
    await latest.add("attempt.started", "0", step=0)
    await latest.add("attempt.settled", "0", step=0, text="Private answer", calls=[])
    await latest.add("turn.closed", "", response="Private answer")
    await open_turn(str(tmp_path / "foreign"))

    snapshot = workspace_conversation_status(journal, workspace)
    assert snapshot["conversations"] == 0
    headless = snapshot["headless"]
    assert (headless["turns"], headless["pending_turns"]) == (8, 6)
    assert headless["latest"]["turn_id"] == latest.id and headless["latest"]["phase"] == "closed"
    assert [entry["turn_id"] for entry in headless["pending"]] == [turn.id for turn in reversed(pending[1:])]
    assert all(entry["phase"] == "ready" for entry in headless["pending"])
    assert "Private" not in json.dumps(snapshot)


def test_offline_display_reads_settled_prompt_and_reply_before_the_selected_turn(tmp_path):
    journal = SessionJournal(tmp_path)
    assert recorded_display_turns(journal, "/repo", "parent", "native") == []
    assert not journal.path.exists()
    prompt = "Prompt before the anchor " * 250
    first = add_turn(journal, "parent", prompt, "First answer", native_id="native")
    other_history = add_turn(journal, "parent", "Other history", "Other answer", native_id="other-history")
    add_turn(journal, "other-parent", "Other parent", "Other answer", native_id="native")
    add_turn(journal, "parent", "Other workspace", "Other answer", workspace="/other", native_id="native")
    add_turn(journal, "parent", "An abandoned proposal", archived=True, native_id="native")
    pending = add_turn(journal, "parent", "An earlier start that settles later", native_id="native")
    anchor = add_turn(journal, "parent", "Selected turn", "Selected answer", native_id="native")
    journal.append(stream=pending, workspace="/repo", parent="parent", category="coding", expected_tail=1,
                   command="end", kind="turn.closed", body={"session_id": "native", "response": "Late answer"})
    latest = add_turn(journal, "parent", "After the anchor", "Latest answer", native_id="native")

    [row] = recorded_display_turns(journal, "/repo", "parent", "native", before_turn=anchor)
    assert (row["turn_id"], row["prompt"], row["response"]) == (first, prompt, "First answer")
    assert "private assembly marker" not in str(row)
    assert recorded_display_turns(journal, "/repo", "parent", "native", before_turn=other_history) == []
    assert [row["turn_id"] for row in recorded_display_turns(journal, "/repo", "parent", "native")] == [
        first, pending, anchor, latest,
    ]


def test_transcript_retains_recorded_limits_and_incomplete_output(tmp_path):
    from wairu.repl.transcript import recorded_turn_rows
    from wairu.sessions.tool_outcomes import OUTPUT_LIMIT_NOTICE, recorded_reply_notices, tool_limit_notice

    journal = SessionJournal(tmp_path)
    ident = add_turn(journal, "parent", "Inspect the checkout", native_id="native")
    journal.append(stream=ident, workspace="/repo", parent="parent", category="coding", expected_tail=1,
                   command="end", kind="turn.closed", body={
                       "session_id": "native", "response": "Inspect result before applying.",
                       "tool_round_limit_reached": 1, "output_truncated": True,
                   })
    [preview] = show_session(journal, "/repo", "parent")["turns"]
    [turn] = recorded_display_turns(journal, "/repo", "parent", "native")
    _, reply = recorded_turn_rows(turn)
    expected = [tool_limit_notice(1), OUTPUT_LIMIT_NOTICE]
    assert list(recorded_reply_notices(preview)) == expected == list(recorded_reply_notices(reply))
    assert reply["kind"] == "diagnostic" and reply["content"] == preview["response"]


def test_workspace_history_uses_the_latest_matching_settled_turn(tmp_path):
    journal = SessionJournal(tmp_path)
    assert browse_sessions(journal, "/repo") == {"sessions": [], "next_cursor": None}
    assert not journal.path.exists()
    add_turn(journal, "parent", "Original subject with STRASSE", "Earlier answer")
    latest_match = add_turn(journal, "parent", "Follow-up", "prefix " * 600 + "The Straße result.")
    head = add_turn(journal, "parent", "An unfinished request")
    add_turn(journal, "other", "A pending STRASSE leak")
    add_turn(journal, "archive", "An archived STRASSE leak", archived=True)
    add_turn(journal, "foreign", "Other checkout STRASSE", "Another answer", workspace="/other")

    [hit] = browse_sessions(journal, "/repo", query="strasse", role="assistant")["sessions"]
    assert hit["match_turn_id"] == latest_match and hit["role"] == "assistant"
    assert "Straße" in hit["excerpt"] and len(hit["excerpt"]) <= 220
    assert hit["title"] == "Original subject with STRASSE"
    assert hit["resume_turn_id"] == head and hit["state"] == "pending"
    assert hit["settled_turns"] == 2
    assert not browse_sessions(journal, "/repo", query="private assembly marker")["sessions"]
    assert not browse_sessions(journal, "/repo", query="leak")["sessions"]
    assert not browse_sessions(journal, "/repo", query="strasse", before="1900-01-01")["sessions"]
    assert show_session(journal, "/repo", "parent", limit=1)["turns"][0]["turn_id"] == latest_match
    with pytest.raises(ValueError, match="Unknown recorded session"):
        show_session(journal, "/repo", "foreign")


def test_pending_conversations_expose_display_prompts_and_keep_their_own_cursor(tmp_path):
    journal = SessionJournal(tmp_path)
    assert not has_pending_workspace_conversation(journal, "/repo")
    assert not journal.path.exists()
    old = add_turn(journal, "old", "Review the migration")
    add_turn(journal, "followup", "Original subject", "Settled answer")
    new = add_turn(journal, "followup", "Check the failed verifier")
    add_turn(journal, "recent", "Newest conversation", "Settled answer")
    add_turn(journal, "archive", "Archived proposal", archived=True)
    add_turn(journal, "foreign", "Another checkout", workspace="/elsewhere")

    assert has_pending_workspace_conversation(journal, "/repo")
    assert has_pending_workspace_conversation(journal, "/elsewhere")
    assert not has_pending_workspace_conversation(journal, "/empty")
    page = browse_sessions(journal, "/repo", pending_only=True, limit=1)
    [followup] = page["sessions"]
    assert (followup["resume_turn_id"], followup["title"], followup["preview"]) == (
        new, "Original subject", "Check the failed verifier",
    )
    journal.append(stream=old, workspace="/repo", parent="old", category="coding", expected_tail=1,
                   command="end", kind="turn.closed", body={"response": "Migration reviewed"})
    [older] = browse_sessions(journal, "/repo", pending_only=True, cursor=page["next_cursor"])["sessions"]
    assert (older["resume_turn_id"], older["title"], older["state"]) == (old, "Review the migration", "pending")
    assert [row["session_id"] for row in browse_sessions(journal, "/repo", pending_only=True)["sessions"]] == ["followup"]
    with pytest.raises(ValueError, match="Invalid history cursor"):
        browse_sessions(journal, "/repo", cursor=page["next_cursor"])
    assert not browse_sessions(journal, "/repo", query="Check the failed verifier")["sessions"]


def test_search_finds_visible_tool_text_and_anchors_the_transcript(tmp_path):
    journal = SessionJournal(tmp_path)
    earlier = add_turn(journal, "parent", "Original subject", "Earlier answer")
    turn = add_turn(journal, "parent", "Inspect an issue", "Completed", tool_texts=(
        "<thinking>private model analysis</thinking>The first Straße clue. " + "context " * 700,
        "The second Straße clue.<thi",
    ))
    add_turn(journal, "parent", "A later question", "A later reply")
    head = add_turn(journal, "parent", "Current question", tool_texts=("pending Straße note",))
    add_turn(journal, "archived", "Abandoned", archived=True, tool_texts=("archived Straße note",))
    foreign = add_turn(journal, "parent", "Elsewhere", "Done", workspace="/elsewhere", tool_texts=("foreign Straße note",))

    [hit] = browse_sessions(journal, "/repo", query="strasse", role="assistant")["sessions"]
    assert hit["match_turn_id"] == turn and hit["resume_turn_id"] == head
    assert hit["role"] == "assistant" and hit["match_tool_seq"] == 5
    assert hit["excerpt"] == "The second Straße clue."
    for term in ("private model analysis", "private tool arguments", "pending Straße", "archived Straße", "foreign Straße"):
        assert not browse_sessions(journal, "/repo", query=term)["sessions"]
    assert not browse_sessions(journal, "/repo", query="strasse", role="user")["sessions"]

    page = show_session(journal, "/repo", "parent", limit=1, at_turn=turn)
    [shown] = page["turns"]
    assert shown["turn_id"] == turn and page["resume_turn_id"] == head
    [preview] = shown["tool_texts"]
    assert preview["seq"] == 3 and preview["text"].startswith("The first Straße clue.")
    assert len(preview["text"]) == 4_000 < preview["text_chars"]
    assert shown["tool_texts_omitted"] == 1
    previous = show_session(journal, "/repo", "parent", cursor=page["next_cursor"])
    assert [row["turn_id"] for row in previous["turns"]] == [earlier]
    for invalid in (head, foreign):
        with pytest.raises(ValueError, match="No settled turn"):
            show_session(journal, "/repo", "parent", at_turn=invalid)


def test_pagination_holds_the_same_heads_after_a_new_turn_settles(tmp_path):
    journal = SessionJournal(tmp_path)
    first = add_turn(journal, "first", "Label kiwi", "First response")
    add_turn(journal, "second", "Label kiwi", "Second response")
    page = browse_sessions(journal, "/repo", query="kiwi", limit=1)
    assert [row["session_id"] for row in page["sessions"]] == ["second"]
    cursor = page["next_cursor"]
    newest = add_turn(journal, "first", "A newer kiwi result", "Another response")
    page = browse_sessions(journal, "/repo", query="KIWI", cursor=cursor)
    assert page["next_cursor"] is None
    assert [(row["session_id"], row["resume_turn_id"]) for row in page["sessions"]] == [("first", first)]
    assert show_session(journal, "/repo", "first")["resume_turn_id"] == newest
    for workspace, query in (("/repo", "other"), ("/other", "kiwi")):
        with pytest.raises(ValueError, match="Invalid history cursor"):
            browse_sessions(journal, workspace, query=query, cursor=cursor)


def test_turn_search_keeps_multiple_matches_per_conversation_and_pins_the_page(tmp_path):
    journal = SessionJournal(tmp_path)
    earliest = add_turn(journal, "parent", "First short marker", "Earlier short marker answer")
    latest = add_turn(journal, "parent", "Another turn", "Later short marker answer")
    foreground = add_turn(journal, "parent", "Pending short marker")
    set_session_title(journal, "/repo", "parent", "short marker title")
    add_turn(journal, "foreign", "Foreign short marker", "Outside checkout", workspace="/other")
    page = browse_sessions(journal, "/repo", query="short marker", by_turn=True, limit=1)
    [hit] = page["sessions"]
    assert hit["match_turn_id"] == latest and hit["resume_turn_id"] == foreground
    assert hit["role"] == "assistant" and "Later short marker answer" in hit["excerpt"]
    cursor = page["next_cursor"]
    with pytest.raises(ValueError, match="Invalid history cursor"):
        browse_sessions(journal, "/repo", query="short marker", cursor=cursor)
    add_turn(journal, "another", "New short marker", "Later appended")
    older = browse_sessions(journal, "/repo", query="SHORT MARKER", cursor=cursor, by_turn=True)
    [hit] = older["sessions"]
    assert hit["match_turn_id"] == earliest and hit["role"] == "user" and older["next_cursor"] is None
    results = browse_sessions(journal, "/repo", query="short marker", role="assistant", by_turn=True)["sessions"]
    assert [row["match_turn_id"] for row in results] == [latest, earliest]
    page = show_session(journal, "/repo", "parent", at_turn=hit["match_turn_id"], limit=1)
    assert page["turns"][0]["response"] == "Earlier short marker answer"


def test_titles_are_workspace_scoped_and_follow_the_browsing_snapshot(tmp_path):
    journal = SessionJournal(tmp_path)
    assert read_session_title(journal, "/repo", "first") is None
    assert not journal.path.exists()
    set_session_title(journal, "/repo", "first", "Review alpha")
    add_turn(journal, "first", "Inspect this fixture", "First response")
    add_turn(journal, "second", "Check the other fixture", "Second response")
    set_session_title(journal, "/foreign", "first", "Private other workspace title")
    pinned = browse_sessions(journal, "/repo", limit=1)

    set_session_title(journal, "/repo", "first", "Review omega")
    assert read_session_title(journal, "/repo", "first") == "Review omega"
    assert read_session_title(journal, "/foreign", "first") == "Private other workspace title"
    [old] = browse_sessions(journal, "/repo", cursor=pinned["next_cursor"])["sessions"]
    assert old["session_id"] == "first" and old["title"] == "Review alpha"
    [found] = browse_sessions(journal, "/repo", query="OMEGA")["sessions"]
    assert found["session_id"] == "first" and found["role"] == "title"
    assert not browse_sessions(journal, "/repo", query="alpha")["sessions"]
    assert not browse_sessions(journal, "/repo", query="other workspace")["sessions"]
    assert show_session(journal, "/repo", "first")["title"] == "Review omega"
    for invalid in ("a\nb", "a\x1bb", "x" * 201):
        with pytest.raises(ValueError, match="1 to 200"):
            set_session_title(journal, "/repo", "first", invalid)


def test_transcript_pages_preserve_the_original_parent_head_and_order(tmp_path):
    journal = SessionJournal(tmp_path)
    turns = [add_turn(journal, "parent", f"Prompt {i}", f"Reply {i}") for i in range(30)]
    add_turn(journal, "parent", "Uncertain output", archived=True)
    pending = add_turn(journal, "parent", "Not settled at the snapshot")
    add_turn(journal, "foreign", "Foreign conversation", "Separate", workspace="/other")
    page = show_session(journal, "/repo", "parent", limit=4)
    first_cursor = page["next_cursor"]
    assert page["resume_turn_id"] == pending and page["settled_turns"] == 30
    seen = [turn["turn_id"] for turn in reversed(page["turns"])]
    journal.append(stream=pending, workspace="/repo", parent="parent", category="coding", expected_tail=1,
                   command="close", kind="turn.closed", body={"response": "Late answer"})
    latest = add_turn(journal, "parent", "Latest", "A later reply")
    while cursor := page["next_cursor"]:
        page = show_session(journal, "/repo", "parent", limit=4, cursor=cursor)
        assert page["resume_turn_id"] == pending and page["settled_turns"] == 30
        seen.extend(turn["turn_id"] for turn in reversed(page["turns"]))
    assert seen == list(reversed(turns))
    assert show_session(journal, "/repo", "parent")["resume_turn_id"] == latest
    with pytest.raises(ValueError, match="Invalid history cursor"):
        show_session(journal, "/other", "parent", cursor=first_cursor)
    with pytest.raises(ValueError, match="Invalid history cursor"):
        show_session(journal, "/repo", "different", cursor=first_cursor)


def test_transcript_includes_only_steering_bound_to_a_settled_attempt(tmp_path):
    journal = SessionJournal(tmp_path)
    turn_id = uuid4().hex
    scope = {"stream": turn_id, "workspace": "/repo", "parent": "parent", "category": "coding"}
    journal.append(**scope, expected_tail=0, command="open", kind="turn.opened", body={
        "parent_session": "parent", "display_prompt": "Operator prompt", "attached_steering": True,
    })
    steer = {"command_id": uuid4().hex, "text": "Keep the Straße result"}
    queue_steering(journal, "/repo", turn_id, steer["command_id"], 1, steer["text"])
    tail = SimpleNamespace(workspace="/repo", id=turn_id, tail=1)
    journal.append(**scope, expected_tail=1, command="started", kind="attempt.started", body={"step": 0, "steering": [steer]},
                   before_insert=lambda db: bind_steering(db, tail, 0, [steer]))
    unconfirmed = {"command_id": uuid4().hex, "text": "Provider never settled this step"}
    queue_steering(journal, "/repo", turn_id, unconfirmed["command_id"], 2, unconfirmed["text"])
    tail.tail = 2
    journal.append(**scope, expected_tail=2, command="unsent", kind="attempt.started", body={"step": 1, "steering": [unconfirmed]},
                   before_insert=lambda db: bind_steering(db, tail, 1, [unconfirmed]))
    journal.append(**scope, expected_tail=3, command="retried", kind="attempt.started", body={"step": 0, "steering": [steer]})
    journal.append(**scope, expected_tail=4, command="settled", kind="attempt.settled", body={"step": 0})
    assert not browse_sessions(journal, "/repo", query="strasse")["sessions"]
    journal.append(**scope, expected_tail=5, command="closed", kind="turn.closed", body={"response": "Finished"})
    pending = add_turn(journal, "parent", "Later pending prompt")
    for role in ("any", "user"):
        [hit] = browse_sessions(journal, "/repo", query="STRASSE", role=role)["sessions"]
        assert hit["role"] == "user" and hit["excerpt"] == steer["text"]
        assert hit["match_steering_position"] == 1
        assert hit["match_turn_id"] == turn_id and hit["resume_turn_id"] == pending
    assert not browse_sessions(journal, "/repo", query="strasse", role="assistant")["sessions"]
    assert not browse_sessions(journal, "/repo", query="provider never settled")["sessions"]
    assert not browse_sessions(journal, "/elsewhere", query="strasse")["sessions"]
    [record] = show_session(journal, "/repo", "parent", at_turn=hit["match_turn_id"])["turns"]
    [delivery] = record["steering"]
    assert delivery == steer | {"timestamp": journal.events("/repo", "coding", turn_id, after=4, limit=1)[0]["at"]}


def test_mixed_history_search_and_snapshot_keep_the_original_turns(tmp_path):
    from wairu.sessions.conversation_index import INTERACTIVE_DARWIN_RECORDING
    from wairu.sessions.session_history import select_session

    journal = SessionJournal(tmp_path / "journal")

    def darwin(parent, prompt, response=None, *, workspace="/repo", display=None, abandoned=False):
        turn = uuid4().hex
        source = {"stream": turn, "workspace": workspace, "parent": parent, "category": INTERACTIVE_DARWIN_RECORDING}
        journal.append(**source, expected_tail=0, command="open", kind="darwin.opened", body={
            "prompt": prompt, "context": "private Darwin context",
            **({"display_prompt": display} if display is not None else {}),
        })
        if response is not None or abandoned:
            journal.append(**source, expected_tail=1, command="end",
                           kind="darwin.abandoned" if abandoned else "darwin.completed",
                           body={} if abandoned else {"response": response})
        return turn

    old = add_turn(journal, "mixed", "Lite needle", "Lite answer")
    done = darwin("mixed", "private Darwin assembly", "Darwin answer", display="Darwin needle")
    darwin("outside", "Foreign needle", "Foreign answer", workspace="/other")
    abandoned = darwin("discarded", "Discarded prompt", abandoned=True)
    pending = darwin("mixed", "Pending request")
    results = browse_sessions(journal, "/repo")
    assert [row["session_id"] for row in results["sessions"]] == ["mixed", "discarded"]
    selected, archived = results["sessions"]
    assert (selected["title"], selected["preview"]) == ("Lite needle", "Pending request")
    assert (selected["state"], selected["settled_turns"], selected["resume_turn_id"]) == ("pending", 2, pending)
    assert (archived["state"], archived["resume_turn_id"]) == ("archived", abandoned)
    assert select_session(journal, "/repo", "mixed").engine == "darwin"
    assert has_pending_workspace_conversation(journal, "/repo")
    assert workspace_conversation_status(journal, "/repo")["latest_pending"]["resume_turn_id"] == pending

    matches = browse_sessions(journal, "/repo", query="needle", by_turn=True)
    assert [row["match_turn_id"] for row in matches["sessions"]] == [done, old]
    assert not browse_sessions(journal, "/repo", query="private")["sessions"]
    latest = show_session(journal, "/repo", "mixed", limit=1)
    assert [(row["turn_id"], row["engine"]) for row in latest["turns"]] == [(done, "darwin")]
    assert latest["turns"][0]["response"] == "Darwin answer"
    add_turn(journal, "other", "Later unrelated request", "Later reply")
    previous = show_session(journal, "/repo", "mixed", limit=1, cursor=latest["next_cursor"])
    assert [(row["turn_id"], row["engine"]) for row in previous["turns"]] == [(old, "lite")]
    assert show_session(journal, "/repo", "mixed", at_turn=done)["turns"][-1]["prompt"] == "Darwin needle"
