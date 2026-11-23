from uuid import uuid4

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.session_history import browse_sessions, show_session


def add_turn(journal, parent, prompt, response=None, *, workspace="/repo", archived=False):
    ident = uuid4().hex
    args = {"stream": ident, "workspace": workspace, "parent": parent, "category": "coding"}
    journal.append(**args, expected_tail=0, command="open", kind="turn.opened", body={
        "parent_session": parent, "display_prompt": prompt, "prompt": "private assembly marker",
    })
    if archived or response is not None:
        journal.append(**args, expected_tail=1, command="end", kind="turn.archived" if archived else "turn.closed",
                       body={"response": response})
    return ident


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
