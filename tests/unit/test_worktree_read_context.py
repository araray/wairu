import json

from llmcore.models import Message, Role

from wairu.sessions.coding_handoff import _literal_extract
from wairu.sessions.headless_compaction import worker_rolling_policy
from wairu.sessions.swarm_compaction import validate_worker_compaction_policy, worker_compaction_policy
from wairu.sessions.swarm_worktrees import WorkerCheckout
from wairu.sessions.worktree_read_context import active_worktree_read_pages, coalesce_worktree_read_pages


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


def test_coalescing_retains_occurrences_and_only_references_identical_rows():
    def page(first, rows, **fields):
        return {"path": "/repo/owned.py", "revision": "sha256:" + "a" * 64, "offset": first,
                "lines": [f"{first + index}|{row}" for index, row in enumerate(rows)], "limit": len(rows),
                "total_lines": 20, "truncated": False, **fields}

    def exchange(call, payload):
        return (Message(role=Role.ASSISTANT, content="", tool_calls=[{
                    "type": "function", "id": call, "function": {"name": "read_file_lines", "arguments": "{}"},
                }]), Message(role=Role.TOOL, content=json.dumps(payload), tool_call_id=call))

    repeated = "Continue with the original acceptance conditions and review the exact source revision."
    first, second = (Message(role=Role.USER, content=repeated) for _ in range(2))
    narrow = page(2, ["second"])
    wide = page(1, ["first", "second", "third"])
    a, b = exchange("a", narrow), exchange("b", wide)
    pages = {a[-1].id: narrow, b[-1].id: wide}
    sources = [first, *a, second, *b]
    old, legacy = _literal_extract(sources, 65_536, native_calls=True, worktree_read_pages=pages)
    new, rows = _literal_extract(sources, 65_536, native_calls=True, worktree_read_pages=pages,
                                 coalesce_worktree_history=True)
    assert [row["source"] for row in legacy] == [row["source"] for row in rows]
    assert rows[0]["text"] == repeated and rows[3]["same_text_as"] == first.id
    assert rows[2]["result_for"] == "a" and rows[2]["numbered_read_from"] == b[-1].id
    assert rows[2]["read_again"]["offset"] == 2 and rows[2]["read_again"]["expected_revision"] == wide["revision"]
    assert rows[-1]["numbered_read"] == wide and new.count(repeated) == 1
    assert old.count(repeated) == 2 and "numbered_read" in legacy[2]
    _, suffix = _literal_extract([second], 65_536, coalesce_worktree_history=True, prior_sources=[first, *a])
    assert suffix[0]["same_text_as"] == first.id

    others = {"partial": page(2, ["econd"], column_offset=1), "snapshot": page(2, ["second"], truncated=True),
              "revision": page(2, ["second"], revision="sha256:" + "b" * 64), "mismatch": page(2, ["different"]),
              "disjoint": page(5, ["fifth"])}
    retained, references = coalesce_worktree_read_pages({"narrow": narrow, "wide": wide, **others})
    assert retained == {"wide": wide, **others} and references == {"narrow": "wide"}


def test_new_worktree_policy_keeps_old_rolling_admissions_readable():
    current = worker_compaction_policy({"auto": "literal", "keep_recent": 2, "rolling_threshold_tokens": 2000})
    previous = {**current, "worktree_continuation_evidence": 1}
    for policy in (current, previous):
        assert validate_worker_compaction_policy(policy) == policy
        opened = {"compaction": policy, "worker": {"worktree": {"assignment": "fixture"}}}
        rolling = worker_rolling_policy(opened)
        assert rolling["preserve_worktree_reads"]
        assert rolling.get("coalesce_worktree_history", False) is (policy == current)
    reader = worker_rolling_policy({"compaction": current, "worker": {}})
    assert "coalesce_worktree_history" not in reader and "preserve_worktree_reads" not in reader
