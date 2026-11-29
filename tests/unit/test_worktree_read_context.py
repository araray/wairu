import json

from llmcore.models import Message, Role

from wairu.sessions.swarm_worktrees import WorkerCheckout
from wairu.sessions.worktree_read_context import active_worktree_read_pages


def test_repeated_windows_and_new_revisions_select_exact_page_occurrences(tmp_path):
    checkout = WorkerCheckout(None, {"path": str(tmp_path), "owned_paths": ["owned.txt"]})
    path = str(tmp_path / "owned.txt")
    messages = []

    def result(tool, payload):
        # The provider can reuse the same tool ID on separate turns.
        messages.append(Message(role=Role.ASSISTANT, content="", tool_calls=[{
            "type": "function", "id": "same-id", "function": {"name": tool, "arguments": "{}"},
        }]))
        message = Message(role=Role.TOOL, content=json.dumps(payload), tool_call_id="same-id")
        messages.append(message)
        return message.id

    def read(offset, revision):
        return result("read_file_lines", {"path": path, "revision": "sha256:" + revision * 64,
                                          "offset": offset, "total_lines": 20, "truncated": False,
                                          "lines": [f"{offset}|source"]})

    def selected(covered=None):
        covered = {message.id for message in messages} if covered is None else covered
        return set(active_worktree_read_pages(checkout, messages, covered))

    first = read(1, "a")
    another_window = read(8, "a")
    same_window = read(1, "a")
    assert selected() == {another_window, same_window}
    assert selected({first, another_window}) == {another_window}
    other_revision = read(8, "b")
    assert selected() == {other_revision}

    result("patch_files", {"status": "stopped", "files": [{"path": path, "state": "before"}]})
    assert selected() == {other_revision}
    result("patch_files", {"status": "applied", "files": [{"path": path, "state": "after"}]})
    assert not selected()
    new_read = read(8, "c")
    assert selected() == {new_read}
