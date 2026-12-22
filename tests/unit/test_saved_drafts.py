from concurrent.futures import ThreadPoolExecutor

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.saved_drafts import ConversationDrafts, parse_saved_draft_command


def test_saved_drafts_share_no_authority_and_never_replace_a_name(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    drafts = ConversationDrafts(journal, "/one", "parent", {"max_entries": 1})
    assert not drafts.list("") and not journal.path.exists()

    with ThreadPoolExecutor(max_workers=2) as executor:
        copies = [executor.submit(drafts.save, "sample", "  Keep the caption.\n\n", ()) for _ in range(2)]
        assert [copy.result() for copy in copies] == ["sample", "sample"]
    assert drafts.restore("sample").text == "  Keep the caption.\n\n"
    assert [row["name"] for row in drafts.list("amp")] == ["sample"]
    assert not drafts.list("unknown")
    for workspace, parent in (("/one", "branch"), ("/two", "parent")):
        other = ConversationDrafts(journal, workspace, parent, {})
        assert not other.list("")
        with pytest.raises(ValueError, match="unavailable"):
            other.restore("sample")
    with pytest.raises(ValueError, match="already in use"):
        drafts.save("sample", "A different caption", ())
    with pytest.raises(ValueError, match="full"):
        drafts.save("new", "A different caption", ())
    for text in ("  /auth key", "! shell text", "test\x1b[0m"):
        with pytest.raises(ValueError, match="chat prompt"):
            drafts.save("unsafe", text, ())
    with journal.transaction(write=True) as db:
        db.execute("UPDATE saved_prompt_drafts SET payload=? WHERE name='sample'", (b'{}',))
    with pytest.raises(ValueError, match="integrity check"):
        drafts.restore("sample")
    assert drafts.drop("sample") == "Dropped draft sample"
    assert not drafts.list("")


def test_draft_command_preserves_multiline_text():
    assert parse_saved_draft_command(" save DRAFT\n  revise this\n\n") == ("save", "draft", "  revise this\n\n")
    assert parse_saved_draft_command("save draft   revise this  ") == ("save", "draft", "revise this  ")
    assert parse_saved_draft_command("") == ("list", "", "")
    with pytest.raises(ValueError, match="Use /draft"):
        parse_saved_draft_command("restore one extra")
