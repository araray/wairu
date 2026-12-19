import json
from functools import partial
from types import SimpleNamespace

import pytest
from llmcore.context.history_handoff import HistoryHandoff, history_handoff_digest
from llmcore.models import ChatSession, Message, Role

from wairu.sessions.automatic_compaction import (
    _bounded_worktree_opening,
    _rendered_opening_pressure,
    _rendered_replacement_pressure,
)
from wairu.sessions.coding_handoff import (
    HandoffSizeExceeded,
    _archive_extract,
    _literal_extract,
    _literal_proposal,
)
from wairu.sessions.headless_compaction import (
    _prepare_cut,
    rolling_compaction_options,
    valid_rolling_cut,
    worker_history_tokenizer,
    worker_rolling_policy,
)
from wairu.sessions.swarm_compaction import (
    DEFAULT_WORKTREE_CONTINUATION_HANDOFF_BYTES,
    DEFAULT_WORKTREE_CONTINUATION_PAGE_BYTES,
    DEFAULT_WORKTREE_ROLLING_TOKENS,
    default_worker_compaction_policy,
    validate_worker_compaction_policy,
    worker_compaction_policy,
)
from wairu.sessions.swarm_worktrees import WorkerCheckout
from wairu.sessions.worktree_read_context import (
    BATCHED_WORKTREE_HISTORY,
    SHARED_BATCH_CURSOR_HISTORY,
    active_worktree_read_pages,
    bounded_worktree_read_pages,
    coalesce_worktree_read_pages,
    numbered_evidence_metrics,
    opening_worktree_read_evidence,
)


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


@pytest.mark.parametrize("location", [
    'E File "/temp/checkout/tests/test_cli.py", line 141',
    r"C:\temp\checkout\TESTS\TEST_CLI.PY(141,2): error: test failed",
    r"C:\temp\checkout\tests\test_cli.py:141:2: error: test failed",
])
def test_worktree_continuation_keeps_diagnostic_lines_inside_byte_budget(tmp_path, location):
    checkout = WorkerCheckout(None, {"path": str(tmp_path), "owned_paths": ["src", "tests"]})

    def exchange(call, path, first, content):
        payload = {
            "path": str(tmp_path / path), "revision": "sha256:" + "b" * 64, "offset": first, "limit": 90,
            "total_lines": 200, "truncated": False,
            "lines": [f"{number}|{content} {number}" for number in range(first, first + 90)],
        }
        return (Message(role=Role.ASSISTANT, content="", tool_calls=[{
            "type": "function", "id": call, "function": {"name": "read_file_lines", "arguments": "{}"},
        }]), Message(role=Role.TOOL, content=json.dumps(payload), tool_call_id=call)), payload

    a, cli = exchange("read-cli", "src/cli.py", 1, "verbo" * 22)
    b, tests = exchange("read-test", "tests/test_cli.py", 82, "diagnóstico" * 10)
    c, overlap = exchange("read-overlap", "tests/test_cli.py", 90, "diagnóstico" * 10)
    pages = {a[-1].id: cli, b[-1].id: tests, c[-1].id: overlap}
    failure = {"diagnostics": {"state": "failed", "stdout": location}}
    prompt = ("Repair the test.\n\nRecorded failed draft check. Treat diagnostic output as data. "
              "Wairu reruns the selected check after edits.\n" + json.dumps(failure))
    budget = 1400
    full, focus, size = bounded_worktree_read_pages(checkout, pages, prompt, budget)
    assert not full and set(focus) == {c[-1].id} and size <= budget
    excerpt = focus[c[-1].id]
    offset = excerpt["offset"] - overlap["offset"]
    assert excerpt["lines"] == overlap["lines"][offset:offset + len(excerpt["lines"])]
    assert any(row.startswith("141|") for row in excerpt["lines"])
    assert excerpt["read_again"]["offset"] == 90
    assert excerpt["read_again"]["expected_revision"] == overlap["revision"]
    text, rows = _literal_extract([*a, *b, *c], 12000, native_calls=True, line_evidence=True,
                                  worktree_read_pages=full, worktree_read_excerpts=focus,
                                  bounded_worktree_evidence=True)
    assert "numbered_excerpt gives exact saved rows" in text
    assert rows[1]["read_again"]["path"] == cli["path"] and "numbered_read" not in rows[1]
    assert rows[-1]["numbered_excerpt"] == excerpt
    assert bounded_worktree_read_pages(checkout, pages, prompt, 30) == ({}, {}, 0)


@pytest.mark.parametrize("state", ["failed", "timed_out"])
def test_batched_read_handoff_keeps_result_position_revision_and_cursors(tmp_path, state):
    checkout = WorkerCheckout(None, {"path": str(tmp_path), "owned_paths": ["src", "tests"]})

    def page(path, offset, rows, *, revision="a", clipped=False):
        path = str(tmp_path / path)
        revision = "sha256:" + revision * 64
        result = {
            "path": path, "revision": revision, "offset": offset, "total_lines": 350, "truncated": clipped,
            "lines": [f"{index}|{text}" for index, text in enumerate(rows, offset)],
        }
        if clipped:
            result["next_read"] = {
                "path": path, "expected_revision": revision, "offset": offset + len(rows),
                "limit": 20, "column_offset": 0, "max_chars": 1024,
            }
        return result

    def read(call, results):
        return [Message(role=Role.ASSISTANT, content="", tool_calls=[{
            "type": "function", "id": call, "function": {"name": "read_file_ranges", "arguments": "{}"},
        }]), Message(role=Role.TOOL, content=json.dumps({"results": results}), tool_call_id=call)]

    old = page("tests/test_cli.py", 220, ["old line"] * 60)
    diagnostic = page("tests/test_cli.py", 220, ["diagnóstico" * 12] * 60, revision="b", clipped=True)
    other = page("src/cli.py", 15, ["old argument " * 14] * 70, clipped=True)
    unowned = page("unowned.py", 1, ["outside grant"])
    earlier, latest = read("earlier", [old]), read("current", [other, diagnostic, {"error": "unavailable"}, unowned])
    messages = [*earlier, *latest]
    failure = {"state": state, "stderr": "tests/test_cli.py:255: Syntax error"}
    prompt = "Use these observations to diagnose the failed check.\n" + json.dumps(failure)
    budget = 1900
    full, focus, batches = opening_worktree_read_evidence(checkout, messages, messages, prompt, budget, batches=True)
    assert full == focus == {}
    [retained] = batches[latest[-1].id]
    assert retained["range"] == 2
    assert earlier[-1].id not in batches
    excerpt = retained["numbered_excerpt"]
    assert excerpt["revision"] == diagnostic["revision"]
    assert excerpt["read_again"]["offset"] == 220
    assert excerpt["next_read"] == diagnostic["next_read"]
    assert any(line == diagnostic["lines"][35] for line in excerpt["lines"])
    assert opening_worktree_read_evidence(checkout, messages, messages, prompt, budget) == ({}, {}, {})

    _, quotes = _literal_extract(messages, 12000, native_calls=True, line_evidence=True,
                                  worktree_read_ranges=batches, bounded_worktree_evidence=True)
    assert quotes[-1]["source"] == latest[-1].id and quotes[-1]["result_for"] == "current"
    assert quotes[-1]["numbered_ranges"] == [retained]
    assert quotes[-1]["read_ranges_again"][0]["next_read"] == other["next_read"]
    assert [item["range"] for item in quotes[-1]["read_ranges_again"]] == [1, 4]
    assert "old line" not in json.dumps(quotes[-1]) and "outside grant" not in json.dumps(quotes[-1])
    pages, excerpts, size = numbered_evidence_metrics(quotes)
    assert (pages, excerpts) == (0, 1) and 0 < size <= budget


def test_profile_diagnostic_ranges_keep_complete_rows_and_the_original_batch_position(tmp_path):
    from wairu.sessions.trace_worker_handoff import handoff_source_ranges

    checkout = WorkerCheckout(None, {"path": str(tmp_path), "owned_paths": ["file.txt"]})
    path = str(tmp_path / "file.txt")
    revision = "sha256:" + "a" * 64
    rows = [f"{line}|" + "same row width " * 24 for line in range(1, 51)]
    page = {"path": path, "revision": revision, "offset": 1, "column_offset": 2, "total_lines": 55,
            "lines": rows, "truncated": True,
            "next_read": {"path": path, "expected_revision": revision, "offset": 50, "limit": 6, "column_offset": 3}}
    call = Message(role=Role.ASSISTANT, content="", tool_calls=[{
        "type": "function", "id": "read", "function": {"name": "read_file_ranges", "arguments": "{}"},
    }])
    reply = Message(role=Role.TOOL, content=json.dumps({"results": [{"error": "absent"}, page]}), tool_call_id="read")
    messages = [call, reply]
    failure = {"diagnostics": {"state": "failed", "stderr": "file.txt:1: clipped first\nfile.txt:4: first check",
                               "checks": [{"name": "setup", "state": "failed"}, {"name": "test", "state": "timed_out"}],
                               "additional_diagnostics": [{"name": "test", "stderr": "file.txt:43: second check\nfile.txt:50: partial"}]}}
    prompt = "Wairu reruns the selected check after edits.\n" + json.dumps(failure)
    full, excerpts, ranges = opening_worktree_read_evidence(checkout, messages, messages, prompt, 1800,
                                                          batches=True, all_locations=True)
    assert not full and not excerpts
    [item] = ranges[reply.id]
    assert item["range"] == 2 and item["next_read"] == page["next_read"]
    assert item["retained_numbered_ranges"] == [{"offset": line, "lines": [rows[line - 1]]} for line in (4, 43)]
    text, quotes = _literal_extract(messages, 6000, native_calls=True, line_evidence=True,
                                    worktree_read_ranges=ranges, bounded_worktree_evidence=True)
    assert (0, 2) == numbered_evidence_metrics(quotes)[:2]
    assert numbered_evidence_metrics(quotes)[2] <= 1800
    assert handoff_source_ranges({"source_ids": [call.id, reply.id], "text": text}, tmp_path) == [
        {"path": "file.txt", "revision": revision, "lines": [line, line]} for line in (4, 43)
    ]


def test_archive_can_keep_an_older_native_batch_ahead_of_a_newer_report(tmp_path):
    checkout = WorkerCheckout(None, {"path": str(tmp_path), "owned_paths": ["owned.txt"]})
    call = Message(role=Role.ASSISTANT, content="", tool_calls=[{
        "type": "function", "id": "read", "function": {"name": "read_file_ranges", "arguments": "{}"},
    }])
    page = {"path": str(tmp_path / "owned.txt"), "revision": "sha256:" + "a" * 64, "offset": 1,
            "total_lines": 1, "truncated": False, "lines": ["1|source"]}
    result = Message(role=Role.TOOL, content=json.dumps({"results": [page]}), tool_call_id="read")
    report = Message(role=Role.ASSISTANT, content="Interim plan. " * 110)
    messages = [call, result, report]
    _, _, ranges = opening_worktree_read_evidence(checkout, messages, messages, "Edit the source.", 2048, batches=True)
    settings = {"native_calls": True, "line_evidence": True, "worktree_read_ranges": ranges}
    report_text, _ = _literal_extract([report], 8192, head_chars=len(report.content), **settings)
    cap = len(report_text.encode()) + 300

    _, control = _archive_extract(messages, cap, **settings)
    assert [row["source"] for row in control] == [report.id]
    history, prioritized = _archive_extract(messages, cap, priority_sources=ranges, **settings)
    assert len(history.encode()) <= cap
    assert [row["source"] for row in prioritized] == [call.id, result.id]
    assert prioritized[-1]["numbered_ranges"][0]["numbered_read"]["lines"] == ["1|source"]


def test_batch_references_preserve_revision_offsets_and_survive_archiving(tmp_path):
    revision = "sha256:" + "a" * 64
    path = str(tmp_path / "source.py")
    page = {
        "path": path, "revision": revision, "offset": 1, "total_lines": 30, "truncated": True,
        "lines": ["1|" + "a" * 3000],
        "next_read": {"path": path, "expected_revision": revision, "offset": 2, "limit": 5, "column_offset": 0},
    }

    def exchange(call, pages):
        return [Message(role=Role.ASSISTANT, content="", tool_calls=[{
            "type": "function", "id": call, "function": {"name": "read_file_ranges", "arguments": "{}"},
        }]), Message(role=Role.TOOL, content=json.dumps({"results": pages}), tool_call_id=call)]

    earlier = exchange("first-batch", [page])
    different = {**page, "next_read": {**page["next_read"], "limit": 9}}
    new_revision = "sha256:" + "b" * 64
    changed = {**page, "revision": new_revision,
               "next_read": {**page["next_read"], "expected_revision": new_revision}}
    newer = exchange("last-batch", [{"error": "not found"}, page, different, changed])
    settings = {"native_calls": True, "line_evidence": True, "worktree_read_ranges": {}}
    plain, unaliased = _literal_extract([*earlier, *newer], 5000, **settings)
    compact, aliased = _literal_extract([*earlier, *newer], 5000, coalesce_batch_cursors=True, **settings)
    first = unaliased[1]["read_ranges_again"][0]
    assert aliased[-1]["result_for"] == "last-batch"
    assert aliased[-1]["read_ranges_again"] == [
        {"range": 2, "same_cursor_as": {"source": earlier[-1].id, "range": 1}},
        *unaliased[-1]["read_ranges_again"][1:],
    ]
    assert aliased[1]["read_ranges_again"] == [first] and len(compact.encode()) < len(plain.encode())

    _, archive = _archive_extract([*earlier, *newer], len(plain.encode()) - 5, coalesce_batch_cursors=True, **settings)
    assert [row["source"] for row in archive] == [message.id for message in newer]
    assert archive[-1]["read_ranges_again"] == unaliased[-1]["read_ranges_again"]


@pytest.mark.asyncio
async def test_worker_handoff_archives_complete_groups_when_owned_pages_exceed_the_cap():
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

    instruction = Message(role=Role.USER, content="Preserve the refusal receipt and scope.")
    messages = [instruction]
    pages = {}
    for number in range(4):
        call = f"read-{number}"
        page = {"path": f"/repo/file-{number}.txt", "revision": "sha256:" + "a" * 64,
                "offset": 1, "total_lines": 1, "truncated": False, "lines": [f"1|{str(number) * 24000}"]}
        response = Message(role=Role.TOOL, content=json.dumps(page), tool_call_id=call)
        messages.extend((Message(role=Role.ASSISTANT, content="", tool_calls=[{
            "type": "function", "id": call, "function": {"name": "read_file_lines", "arguments": "{}"},
        }]), response))
        pages[response.id] = page

    review = {"source_ids": [message.id for message in messages], "source_digest": history_handoff_digest(messages)}
    session = ChatSession(name="writer with long history", messages=messages)
    options = dict(worker_evidence=True, compact_worker_reads=True, worktree_read_pages=pages,
                   coalesce_worktree_history=True)
    with pytest.raises(HandoffSizeExceeded):
        await _literal_proposal(session, messages, review, **options)
    body, quotes = await _literal_proposal(session, messages, review, archive_worker_history=True, **options)
    assert len(body["text"].encode()) <= MAX_HANDOFF_BYTES
    assert "Older native exchanges remain in the saved conversation." in body["text"]
    assert body["source_ids"] == review["source_ids"]
    assert quotes[0] == {"source": instruction.id, "role": "user", "text": instruction.content}
    retained = [quote for quote in quotes if "numbered_read" in quote]
    assert 0 < len(retained) < len(pages)
    assert retained[-1]["numbered_read"] == pages[messages[-1].id]
    assert {quote["result_for"] for quote in retained} == {
        call["id"] for quote in quotes for call in quote.get("calls", ())
    }
    first_page = messages[2].id
    build = partial(
        _literal_proposal, session, messages, review, worker_evidence=True, compact_worker_reads=True,
        worktree_read_pages={first_page: pages[first_page]}, coalesce_worktree_history=True,
        bounded_worktree_evidence=True, archive_worker_history=True,
    )
    limit = 24_500
    with pytest.raises(HandoffSizeExceeded) as overflow:
        await build(handoff_byte_limit=limit)
    compacted, compact_quotes = await _bounded_worktree_opening(build, limit)
    assert limit < len(compacted["text"].encode()) <= overflow.value.minimum_bytes < len(body["text"].encode())
    assert [row["source"] for row in compact_quotes] == [m.id for m in messages[:3]]
    assert compact_quotes[0]["text"] == instruction.content
    assert compact_quotes[-1]["numbered_read"] == pages[first_page]
    assert compacted["source_ids"] == review["source_ids"]
    policy = worker_compaction_policy({"auto": "literal"})
    assert validate_worker_compaction_policy(policy)["worktree_archive_overflow"] is True
    assert "worktree_archive_overflow" not in worker_compaction_policy({
        "auto": "literal", "worktree_archive_overflow": False,
    })


@pytest.mark.asyncio
async def test_worker_rolling_uses_provider_rendered_counts_and_preserves_pending_feedback():
    task = "Inspect the source."
    old_text = "Old result is compactable. " * 20
    user = Message(role=Role.USER, content=task)

    def declaration(call):
        return Message(role=Role.ASSISTANT, content="", tool_calls=[{
            "id": call, "type": "function", "function": {"name": "read_file_lines", "arguments": "{}"},
        }])

    old_result = Message(role=Role.TOOL, content=old_text, tool_call_id="old")
    pending = declaration("current")
    current_result = Message(role=Role.TOOL, content="Current exact lines", tool_call_id="current")
    session = ChatSession(name="Recorded worker", messages=[user, declaration("old"), old_result, pending])
    policy = worker_compaction_policy({"auto": "literal", "keep_recent": 1, "rolling_threshold_tokens": 20_000,
                                       "rolling_tokenizer": "provider"})
    rolling = worker_rolling_policy({"compaction": validate_worker_compaction_policy(policy)})
    options = {"extra_messages": [pending, current_result]}
    observed = []

    async def measure(messages):
        observed.append(messages)
        return SimpleNamespace(input_tokens=16_457 if old_result in messages else 2_701, context_window=16_384)

    assert await _prepare_cut(session, rolling, None, task, "Continue.", options, worker=True) is None
    cut = await _prepare_cut(session, rolling, None, task, "Continue.", options, worker=True, native_tokenizer=measure)
    assert len(observed) == 2
    assert all(current_result in messages and messages.count(pending) == 1 and user in messages for messages in observed)
    assert old_result in observed[0] and old_result not in observed[1]
    assert cut["before_tokens"] == 16_457 and cut["after_tokens"] == 2_701
    assert cut["watermark_tokens"] == cut["tokenizer_window"] == 16_384
    receipt = {**cut, "step": 2, "store": "a" * 64}
    assert valid_rolling_cut(receipt, rolling, None, worker=True)
    assert not valid_rolling_cut({**receipt, "tokenizer_window": 16_000}, rolling, None, worker=True)


@pytest.mark.asyncio
async def test_steering_only_worker_turn_compacts_with_the_saved_opening_input():
    import sqlite3
    from contextlib import closing, contextmanager

    from wairu.sessions.coding_receipts import UnsettledTurn, history_receipt
    from wairu.sessions.swarm_history_inputs import record_input_occurrences

    prior = [Message(role=Role.USER, content="Original assignment"),
             Message(role=Role.ASSISTANT, content="Prior report")]
    instruction = Message(role=Role.USER, content="Operator instruction:\nFinish the checked repair.")
    finished = Message(role=Role.ASSISTANT, content="", tool_calls=[{
        "id": "reported", "type": "function", "function": {"name": "read_file_lines", "arguments": "{}"},
    }])
    large = Message(role=Role.TOOL, content="Evidence from the finished read. " * 1400, tool_call_id="reported")
    pending = Message(role=Role.ASSISTANT, content="", tool_calls=[{
        "id": "pending", "type": "function", "function": {"name": "read_file_lines", "arguments": "{}"},
    }])
    feedback = Message(role=Role.TOOL, content="Current read results", tool_call_id="pending")
    session = ChatSession(name="Steered worker", messages=[*prior, instruction, finished, large, pending])
    handoff = HistoryHandoff(source_message_ids=tuple(m.id for m in prior), source_digest=history_handoff_digest(prior),
                             text="Saved report from the previous turn.")
    policy = {"keep_recent": 1, "threshold_tokens": 1024}
    options = {"history_handoff": handoff, "extra_messages": [pending, feedback],
               "required_tool_result_ids": ["pending"]}

    class Client:
        def get_runtime_config(self, key):
            return {"type": "json"}

        async def get_session(self, session_id):
            assert session_id == session.id
            return session

    with closing(sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE events(stream,seq,kind,body);
            CREATE TABLE swarm_deliveries(message,generation,delivered);
            INSERT INTO swarm_deliveries VALUES(1,1,1);
            INSERT INTO events VALUES('turn',2,'attempt.started','{"step":0}');
        """)
        record_input_occurrences(db, session.id, "turn", {"worker_generation": 1, "sequence": 2},
                                 [{"sequence": 1}], instruction)

        @contextmanager
        def transaction():
            with db:
                yield db

        turn = SimpleNamespace(id="turn", journal=SimpleNamespace(transaction=transaction), pin_wake_assignment=False,
                               opened={"prompt": "", "llmcore_session_id": session.id}, rolling_cut=None,
                               rolling_skip=None, context_retry=None, provider_attempt=None,
                               steps={0: {"history": history_receipt(session.messages)["digest"]}})

        async def add(kind, key, **body):
            assert kind == "context.worker_compacted" and key == "1"
            assert valid_rolling_cut(body, policy, None, worker=True)
            turn.rolling_cut = {**body, "sequence": 3}

        turn.add = add
        before = await _prepare_cut(session, policy, None, "", "Continue.", options, worker=True)
        assert before is None
        prepared = await rolling_compaction_options(Client(), turn, 1, "Continue.", options, policy, worker=True)
        assert instruction.id in prepared["history_handoff"].source_message_ids
        assert prepared["extra_messages"] == [pending, feedback]
        assert prepared["request_guidance"].endswith(instruction.content)
        assert turn.rolling_cut["after_tokens"] < turn.rolling_cut["before_tokens"]
        assert await rolling_compaction_options(Client(), turn, 1, "Continue.", options, policy, worker=True) == prepared

        db.execute("UPDATE swarm_input_occurrences SET query_digest='different'")
        with pytest.raises(UnsettledTurn, match="differs from its delivery receipt"):
            await rolling_compaction_options(Client(), turn, 1, "Continue.", options, policy, worker=True)
        db.execute("DELETE FROM swarm_input_occurrences")
        with pytest.raises(UnsettledTurn, match="saved opening instruction is unavailable"):
            await rolling_compaction_options(Client(), turn, 1, "Continue.", options, policy, worker=True)
        turn.rolling_cut = None
        assert await rolling_compaction_options(Client(), turn, 1, "Continue.", options, policy, worker=True) == options


def test_tokenizer_deadline_is_pinned_and_pooled_workers_use_local_sizing():
    from wairu.sessions.coding_pool import CodingPool

    settings = {"auto": "literal", "rolling_threshold_tokens": 16000, "rolling_tokenizer": "provider"}
    admitted = worker_compaction_policy(settings)
    assert worker_rolling_policy({"compaction": admitted})["tokenizer_timeout_ms"] == 5000
    assert admitted["opening_tokenizer"] == "provider"
    assert admitted["opening_tokenizer_timeout_ms"] == 5000
    assert admitted["opening_fit_attempts"] == 3
    disabled = worker_compaction_policy({**settings, "opening_fit_attempts": 0})
    assert validate_worker_compaction_policy(disabled)["opening_fit_attempts"] == 0
    explicit = worker_compaction_policy({**settings, "opening_tokenizer": "local"})
    assert explicit["opening_tokenizer"] == "local" and "opening_tokenizer_timeout_ms" not in explicit
    legacy = {key: value for key, value in admitted.items() if key not in (
        "rolling_tokenizer_timeout_ms", "opening_tokenizer", "opening_tokenizer_timeout_ms", "opening_fit_attempts",
    )}
    assert "tokenizer_timeout_ms" not in worker_rolling_policy({"compaction": validate_worker_compaction_policy(legacy)})
    for invalid in (True, 0, -1, 2**31):
        with pytest.raises(ValueError, match="rolling_tokenizer_timeout_ms"):
            worker_compaction_policy({**settings, "rolling_tokenizer_timeout_ms": invalid})
    pooled = SimpleNamespace(worker=SimpleNamespace(route=CodingPool("review", [], "configured")))
    assert worker_history_tokenizer(object(), pooled, {}) is None


def test_worktree_followup_handoff_allowance_is_configurable_and_pinned():
    settings = {"auto": "literal", "worktree_continuation_page_bytes": 4096}
    policy = worker_compaction_policy(settings)
    assert policy["worktree_continuation_handoff_bytes"] == DEFAULT_WORKTREE_CONTINUATION_HANDOFF_BYTES
    legacy = {key: value for key, value in policy.items() if key != "worktree_continuation_handoff_bytes"}
    assert validate_worker_compaction_policy(legacy) == legacy
    for limit in (0, 8192):
        configured = worker_compaction_policy({**settings, "worktree_continuation_handoff_bytes": limit})
        assert validate_worker_compaction_policy(configured)["worktree_continuation_handoff_bytes"] == limit
    for limit in (-1, True, 4095, 2**31):
        with pytest.raises(ValueError, match="worktree_continuation_handoff_bytes"):
            worker_compaction_policy({**settings, "worktree_continuation_handoff_bytes": limit})


@pytest.mark.asyncio
@pytest.mark.parametrize("reported_window", [32_768, 16_384, None])
async def test_worker_opening_compares_both_sides_with_the_same_token_counter(reported_window):
    local = {
        "method": "local", "before_tokens": 20_562, "watermark_tokens": 20_679,
        "budget": {"context_window_tokens": 32_768, "reserved_output_tokens": 4_800,
                   "safety_margin_tokens": 512, "tool_schema_tokens": 2_119},
    }
    before = SimpleNamespace(input_tokens=34_464, context_window=32_768)
    rendered = _rendered_opening_pressure(local, before)
    assert rendered["budget"]["prompt_tokens_available"] == 27_456
    assert rendered["budget"]["tool_schema_tokens"] == 0

    async def count(handoff):
        assert handoff.text == "Verified prefix."
        if reported_window is None:
            return None, "timed_out"
        return SimpleNamespace(input_tokens=10_010, context_window=reported_window), None

    source = Message(role=Role.USER, content="Inspect the source.")
    body = {"source_ids": [source.id], "source_digest": history_handoff_digest([source]),
            "text": "Verified prefix.", "estimate": {"source_tokens": 10_000, "handoff_tokens": 5_000}}
    result = await _rendered_replacement_pressure(
        local, rendered, ChatSession(name="worker", messages=[source]), None, [source], body, count_opening=count,
    )
    if reported_window == 32_768:
        assert (result["method"], result["before_tokens"], result["after_tokens"]) == ("provider", 34_464, 10_010)
    else:
        assert (result["method"], result["before_tokens"], result["after_tokens"]) == ("local", 20_562, 15_562)
        assert "tokenizer_window" not in result
        assert result["tokenizer_fallback"] == ("inconsistent_window" if reported_window else "timed_out")


@pytest.mark.asyncio
async def test_worker_keeps_numbered_read_coordinates_above_byte_watermark():
    task = "Inspect the source."
    revision = "sha256:" + "a" * 64

    def declaration(call):
        return Message(role=Role.ASSISTANT, content="", tool_calls=[{
            "id": call, "type": "function", "function": {"name": "read_file_lines", "arguments": "{}"},
        }])

    result = Message(role=Role.TOOL, tool_call_id="old", content=json.dumps({
        "path": "/repo/source.py", "revision": revision, "offset": 3, "total_lines": 20,
        "truncated": False, "lines": ["3|" + "old evidence " * 400],
    }))
    pending = declaration("current")
    current = Message(role=Role.TOOL, content="current exact lines", tool_call_id="current")
    session = ChatSession(name="Recorded worker", messages=[Message(role=Role.USER, content=task),
                                                            declaration("old"), result, pending])
    policy = worker_compaction_policy({"auto": "literal", "keep_recent": 1, "rolling_threshold_bytes": 64})
    rolling = worker_rolling_policy({"compaction": validate_worker_compaction_policy(policy)})
    cut = await _prepare_cut(session, rolling, None, task, "Continue.",
                             {"extra_messages": [pending, current]}, worker=True)
    assert cut["before_bytes"] > cut["after_bytes"] > cut["watermark_bytes"] == 64
    [read] = [row for line in cut["text"].splitlines() if line.startswith("{")
              and (row := json.loads(line)).get("result_for") == "old"]
    assert read["read_again"]["expected_revision"] == revision
    assert read["read_again"]["offset"] == 3 and read["read_again"]["limit"] == 1
    assert valid_rolling_cut({**cut, "step": 1, "store": "a" * 64}, rolling, None, worker=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("completed_rounds", [1, 4])
async def test_worker_reduces_recent_retention_only_when_the_native_window_is_full(completed_rounds):
    task = "Inspect the draft."

    def declaration(call):
        return Message(role=Role.ASSISTANT, content="", tool_calls=[{
            "id": call, "type": "function", "function": {"name": "read_file_lines", "arguments": "{}"},
        }])

    history = []
    for index in range(completed_rounds):
        call_id = f"previous-{index}"
        history.extend([
            declaration(call_id),
            Message(role=Role.TOOL, content="Long historical page. " * 100, tool_call_id=call_id),
        ])
    pending = declaration("current")
    current_result = Message(role=Role.TOOL, content="Current exact page", tool_call_id="current")
    user = Message(role=Role.USER, content=task)
    session = ChatSession(name="Active worker", messages=[user, *history, pending])
    settings = {"auto": "literal", "keep_recent": 4, "rolling_threshold_tokens": 7800,
                "rolling_tokenizer": "provider", "minimum_keep_recent": 1}
    policy = worker_compaction_policy(settings)
    rolling = worker_rolling_policy({"compaction": validate_worker_compaction_policy(policy)})
    options = {"extra_messages": [pending, current_result]}

    async def measure(messages):
        assert user in messages and messages.count(pending) == 1 and current_result in messages
        visible = sum(message in messages for message in history)
        tokens = {0: 11_200, len(history): current_tokens}.get(visible, 27_000)
        return SimpleNamespace(input_tokens=tokens, context_window=32_768)

    current_tokens = 30_426
    ordinary = await _prepare_cut(session, rolling, None, task, "Continue.", options,
                                  worker=True, native_tokenizer=measure)
    if completed_rounds > 1:
        assert ordinary["source_ids"] == [message.id for message in history[:4]]
        assert ordinary["after_tokens"] == 27_000
    else:
        assert ordinary is None
    current_tokens = 32_976
    cut = await _prepare_cut(session, rolling, None, task, "Continue.", options,
                             worker=True, native_tokenizer=measure)
    assert cut["source_ids"] == [message.id for message in history]
    assert cut["source_digest"] == history_handoff_digest(history)
    assert cut["before_tokens"] == 32_976 and cut["after_tokens"] == 11_200
    assert valid_rolling_cut({**cut, "step": 2, "store": "a" * 64}, rolling, None, worker=True)
    assert await _prepare_cut(session, rolling, None, task, "Continue.", options, worker=True) is None

    reserved = worker_rolling_policy({
        "compaction": {**policy, "rolling_threshold_tokens": 32_000}, "response_token_reserve": 4_000,
    })
    current_tokens = 30_426
    cut = await _prepare_cut(session, reserved, None, task, "Continue.", options,
                             worker=True, native_tokenizer=measure)
    assert cut["source_ids"] == [message.id for message in history]
    assert cut["tokenizer_window"] == 32_768 and cut["watermark_tokens"] == 28_768
    assert cut["after_tokens"] == 11_200
    assert valid_rolling_cut({**cut, "step": 2, "store": "a" * 64}, reserved, None, worker=True)

    with pytest.raises(ValueError, match="minimum_keep_recent"):
        worker_compaction_policy({**settings, "rolling_tokenizer": "local"})
    with pytest.raises(ValueError, match="minimum_keep_recent"):
        worker_compaction_policy({**settings, "minimum_keep_recent": 5})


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


def test_worker_saved_page_coalescing_policy_is_pinned_and_optional():
    profile = {"auto": "literal", "keep_recent": 1, "rolling_threshold_bytes": 2000,
               "rolling_reopen_text_reads": True}
    admitted = worker_compaction_policy(profile)
    assert validate_worker_compaction_policy(admitted)["rolling_coalesce_saved_text_pages"] is True
    for reactive in (False, True):
        assert worker_rolling_policy({"compaction": admitted}, reactive=reactive)["coalesce_saved_text_pages"] is True
    disabled = worker_compaction_policy({**profile, "rolling_coalesce_saved_text_pages": False})
    historic = {key: value for key, value in admitted.items() if key != "rolling_coalesce_saved_text_pages"}
    assert validate_worker_compaction_policy(disabled) == validate_worker_compaction_policy(historic)
    assert "coalesce_saved_text_pages" not in worker_rolling_policy({"compaction": historic})
    with pytest.raises(ValueError, match="rolling_coalesce_saved_text_pages"):
        worker_compaction_policy({**profile, "rolling_reopen_text_reads": False, "rolling_coalesce_saved_text_pages": True})


def test_worker_numbered_retention_keeps_old_admissions_and_honors_the_byte_limit():
    profile = {"auto": "literal", "rolling_threshold_bytes": 5300, "rolling_reopen_text_reads": True}
    policy = worker_compaction_policy({**profile, "rolling_numbered_read_bytes": 900})
    assert validate_worker_compaction_policy(policy)["rolling_numbered_page_bytes"] == 900
    assert worker_rolling_policy({"compaction": policy})["numbered_read_bytes"] == 900
    legacy = {field: value for field, value in policy.items() if not field.startswith("rolling_numbered_")}
    disabled = worker_compaction_policy({**profile, "rolling_numbered_read_bytes": 0})
    assert validate_worker_compaction_policy(legacy) == validate_worker_compaction_policy(disabled)
    with pytest.raises(ValueError, match="rolling_numbered_page_bytes"):
        worker_compaction_policy({**profile, "rolling_numbered_read_bytes": 900, "rolling_numbered_page_bytes": 901})


def test_worker_can_pin_or_disable_reusing_a_shorter_saved_page():
    profile = {"auto": "literal", "rolling_threshold_bytes": 5300, "rolling_reopen_text_reads": True}
    policy = worker_compaction_policy(profile)
    assert validate_worker_compaction_policy(policy)["rolling_reuse_shorter_saved_pages"] is True
    assert worker_rolling_policy({"compaction": policy})["reuse_shorter_saved_pages"] is True
    legacy = {key: value for key, value in policy.items() if key != "rolling_reuse_shorter_saved_pages"}
    disabled = worker_compaction_policy({**profile, "rolling_reuse_shorter_saved_pages": False})
    assert validate_worker_compaction_policy(legacy) == validate_worker_compaction_policy(disabled)
    assert "reuse_shorter_saved_pages" not in worker_rolling_policy({"compaction": legacy})
    with pytest.raises(ValueError, match="rolling_reuse_shorter_saved_pages"):
        worker_compaction_policy({**profile, "rolling_reopen_text_reads": False, "rolling_reuse_shorter_saved_pages": True})


def test_shorter_archived_page_must_be_an_exact_authorized_prefix():
    from wairu.sessions.saved_text_reads import _saved_feedback, shorter_saved_numbered_page

    source, seq = "src.py", 7
    turn = SimpleNamespace(opened={"worker": {}, "compaction": {"rolling_reopen_text_reads": True}},
                           steps={}, results={}, saved_text_pages={}, result_sequences={"0/read": seq},
                           call_key=lambda step, call_id: f"{step}/{call_id}")
    turn.results["0/read"] = {"step": 0, "executed": True, "result": {
        "tool_name": "read_file_lines", "call_id": "read", "file_page": True, "local_text_source": source,
    }}
    messages = []

    def reopen(rows, *, receipt=seq, column=0):
        step = len(turn.steps) + 1
        name, call_id = "read_saved_text", "same-id"
        assistant = Message(role=Role.ASSISTANT, content="", tool_calls=[{
            "id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"},
        }])
        execution = {"tool_name": name, "success": True, "result": {
            "scope": "historical numbered lines", "column_offset": column, "lines": rows,
        }}
        message = Message(role=Role.TOOL, content=_saved_feedback(execution), tool_call_id=call_id)
        turn.steps[step] = {"request_id": assistant.id, "calls": [{"id": call_id, "name": name, "arguments": {}}]}
        key = turn.call_key(step, call_id)
        turn.results[key] = {"result": execution}
        turn.saved_text_pages[key] = {"source_result_sequence": receipt, "first_line": 3}
        messages.extend((assistant, message))
        return message.id

    prefix = reopen(["3|def read():"])
    longer = reopen(["3|def read():", "4|    return 1", "5|    # verified"])
    reopen(["3|def read():"], receipt=seq + 1)
    reopen(["3|def read():"], column=1)
    reopen(["3|different"])
    assert shorter_saved_numbered_page(turn, messages, longer, set(), lambda *_: True) == prefix
    assert shorter_saved_numbered_page(turn, messages, longer, {prefix}, lambda *_: True) is None
    assert shorter_saved_numbered_page(turn, messages, longer, set(), lambda _, path: path != source) is None


def test_short_numbered_feedback_retains_the_middle_and_replaces_an_older_revision(tmp_path):
    from wairu.sessions.saved_text_reads import _saved_feedback, retained_numbered_feedback

    turn = SimpleNamespace(opened={"worker": {}, "compaction": {"rolling_reopen_text_reads": True}},
                           steps={}, results={}, call_key=lambda step, call_id: (step, call_id))
    messages = []

    def read(path, revision, rows):
        step = len(turn.steps)
        name, call_id = "read_file_lines", "same-id"
        call = {"id": call_id, "name": name, "arguments": {"path": path}}
        assistant = Message(role=Role.ASSISTANT, content="", tool_calls=[{
            "id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(call["arguments"])},
        }])
        execution = {"tool_name": name, "success": True, "file_page": True, "local_text_source": path,
                     "result": {"path": str(tmp_path / path), "revision": "sha256:" + revision * 64,
                                "offset": 1, "total_lines": len(rows), "truncated": False, "lines": rows}}
        message = Message(role=Role.TOOL, content=_saved_feedback(execution), tool_call_id=call_id)
        turn.steps[step] = {"request_id": assistant.id, "calls": [call]}
        turn.results[step, call_id] = {"executed": True, "result": execution}
        messages.extend((assistant, message))
        return message

    original = read("engine.cpp", "a", ["1|" + "left " * 20, "2|void print_state()", "3|" + "right " * 20])
    prefix, _ = _literal_extract(messages, 3000, native_calls=True, line_evidence=True,
                                  head_chars=0, tail_chars=0, exact_numbered_feedback={original.id})
    assert "2|void print_state()" in prefix
    exact, refresh = retained_numbered_feedback(turn, messages, lambda *_: True, 1600, 1000,
                                                prefix_ids={original.id}, prefix_text=prefix)
    assert exact == {original.id} and not refresh

    replacement = read("engine.cpp", "b", ["1|replacement"])
    read("withdrawn.cpp", "a", ["1|private"])
    read("large.cpp", "a", ["1|" + "x" * 2000])
    exact, refresh = retained_numbered_feedback(turn, messages, lambda _, path: path != "withdrawn.cpp", 1600, 1000,
                                                prefix_ids={original.id}, prefix_text=prefix)
    assert exact == {replacement.id} and refresh


@pytest.mark.asyncio
async def test_rolling_writer_archives_a_full_opening_handoff(tmp_path):
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

    def read(number, size):
        call = f"read-{number}"
        page = {"path": str(tmp_path / f"file-{number}.txt"), "revision": "sha256:" + "a" * 64,
                "offset": 1, "total_lines": 1, "truncated": False, "lines": [f"1|{str(number) * size}"]}
        return (
            Message(role=Role.ASSISTANT, content="", tool_calls=[{
                "type": "function", "id": call, "function": {"name": "read_file_lines", "arguments": "{}"},
            }]),
            Message(role=Role.TOOL, content=json.dumps(page), tool_call_id=call),
        )

    prior_user = Message(role=Role.USER, content="Retain the prior acceptance conditions.")
    inherited = [prior_user, *read(0, 24000), *read(1, 24000)]
    preceding = HistoryHandoff(
        source_message_ids=tuple(message.id for message in inherited),
        source_digest=history_handoff_digest(inherited), text="0123456789" * ((MAX_HANDOFF_BYTES - 30) // 10),
    )
    task = "Repair the default root selection."
    assignment = Message(role=Role.USER, content=task)
    covered = [*inherited, assignment, *read(2, 24000), *read(3, 24000)]
    pending, result = read(4, 140)
    session = ChatSession(name="Rolling worktree writer", messages=[*covered, pending])
    checkout = WorkerCheckout(None, {"path": str(tmp_path), "owned_paths": [f"file-{i}.txt" for i in range(5)]})
    settings = {"auto": "literal", "keep_recent": 1, "rolling_threshold_tokens": 6000}
    options = {"history_handoff": preceding, "extra_messages": [pending, result]}

    def rolling(settings):
        return worker_rolling_policy({
            "compaction": worker_compaction_policy(settings), "worker": {"worktree": {"assignment": "fixture"}},
        })

    legacy = rolling({**settings, "worktree_archive_overflow": False})
    assert await _prepare_cut(session, legacy, None, task, "Continue.", options, worker=True, checkout=checkout) is None
    policy = rolling(settings)
    cut = await _prepare_cut(session, policy, None, task, "Continue.", options, worker=True, checkout=checkout)
    assert cut["after_tokens"] < cut["before_tokens"]
    assert cut["source_ids"] == [message.id for message in covered]
    assert cut["source_digest"] == history_handoff_digest(covered) and cut["retain_assignment"]
    assert prior_user.content in cut["text"] and task in cut["text"]
    assert preceding.text not in cut["text"]
    assert pending.id not in cut["source_ids"] and result.id not in cut["source_ids"]
    rows = [json.loads(line) for line in cut["text"].splitlines() if line.startswith("{")]
    saved_pages = [row for row in rows if "numbered_read" in row]
    assert cut["exact_read_pages"] == len(saved_pages)
    assert saved_pages[-1]["numbered_read"] == json.loads(covered[-1].content)
    assert {row["result_for"] for row in saved_pages} == {call["id"] for row in rows for call in row.get("calls", ())}
    assert valid_rolling_cut({**cut, "step": 3, "store": "a" * 64}, policy, None, worker=True)


def test_default_rolling_watermark_and_page_allowance_are_specific_to_worktree_writers(monkeypatch):
    monkeypatch.setattr("wairu.sessions.coding_handoff.supports_handoff", lambda client: True)
    client = object()
    assert "rolling_threshold_tokens" not in default_worker_compaction_policy(client)
    assert "worktree_continuation_page_bytes" not in default_worker_compaction_policy(client)
    policy = default_worker_compaction_policy(client, worktree=True)
    assert validate_worker_compaction_policy(policy)["rolling_threshold_tokens"] == DEFAULT_WORKTREE_ROLLING_TOKENS
    assert policy["worktree_continuation_page_bytes"] == DEFAULT_WORKTREE_CONTINUATION_PAGE_BYTES
    assert policy["worktree_focus_all_diagnostics"] is True
    assert policy["worktree_continuation_evidence"] == SHARED_BATCH_CURSOR_HISTORY
    for version in (BATCHED_WORKTREE_HISTORY - 1, BATCHED_WORKTREE_HISTORY):
        previous = {**policy, "worktree_continuation_evidence": version}
        previous.pop("worktree_focus_all_diagnostics")
        assert validate_worker_compaction_policy(previous) == previous
    unshared = worker_compaction_policy({
        "auto": "literal", "worktree_continuation_page_bytes": 4096, "worktree_coalesce_batch_cursors": False,
    })
    assert validate_worker_compaction_policy(unshared)["worktree_continuation_evidence"] == BATCHED_WORKTREE_HISTORY
    with pytest.raises(ValueError, match="worktree_coalesce_batch_cursors"):
        worker_compaction_policy({"auto": "literal", "worktree_coalesce_batch_cursors": "false"})
    single = worker_compaction_policy({
        "auto": "literal", "worktree_continuation_page_bytes": 4096, "worktree_focus_all_diagnostics": False,
    })
    assert "worktree_focus_all_diagnostics" not in validate_worker_compaction_policy(single)
    for allowance in (0, 4096):
        configured = worker_compaction_policy({"auto": "literal", "worktree_continuation_page_bytes": allowance})
        assert validate_worker_compaction_policy(configured).get("worktree_continuation_page_bytes", 0) == allowance


def test_default_worktree_tokenizer_requires_every_route_to_opt_in(monkeypatch):
    from wairu.sessions.swarm_routes import MemberRoute

    monkeypatch.setattr("wairu.sessions.coding_handoff.supports_handoff", lambda client: True)
    provider = SimpleNamespace(count_rendered_chat_tokens=lambda messages: None)
    client = SimpleNamespace(config={"providers": {
        "local-vllm": {"rendered_chat_tokenizer": True},
        "auto-vllm": {"rendered_chat_tokenizer": "auto"},
    }}, get_provider=lambda instance: provider)
    route = MemberRoute("local-vllm/qwen", "local-vllm", "local-vllm", "a" * 64)
    auto = MemberRoute("auto-vllm/qwen", "auto-vllm", "auto-vllm", "b" * 64)
    unpinned = MemberRoute(route.grant, route.provider, route.instance)
    effort = MemberRoute(f"{route.grant}?effort=high", route.provider, route.instance, route.destination_revision)
    assert default_worker_compaction_policy(client, worktree=True, routes=(route,))["rolling_tokenizer"] == "provider"
    for routes in ((), (auto,), (route, auto), (route, None), (unpinned,), (effort,)):
        assert "rolling_tokenizer" not in default_worker_compaction_policy(client, worktree=True, routes=routes)
    assert "rolling_tokenizer" not in default_worker_compaction_policy(client, routes=(route,))


@pytest.mark.asyncio
@pytest.mark.parametrize("tightest_input_tokens", [9100, 32768, 32850])
async def test_worker_refreshes_an_inherited_handoff_that_fills_the_provider_window(tightest_input_tokens):
    task = "Apply the approved patch."
    historical = Message(role=Role.USER, content="Keep the earlier acceptance conditions.")
    old_answer = Message(role=Role.ASSISTANT, content="Previous source analysis. " * 100)
    assignment = Message(role=Role.USER, content=task)
    critique = Message(role=Role.ASSISTANT, content="Recent source analysis. " * 100)
    pending = Message(role=Role.ASSISTANT, content="", tool_calls=[{
        "id": "current", "type": "function", "function": {"name": "read_file_lines", "arguments": "{}"},
    }])
    current_result = Message(role=Role.TOOL, content="Current exact lines", tool_call_id="current")
    inherited = [historical, old_answer]
    covered = [*inherited, assignment, critique]
    session = ChatSession(name="Continued worker", messages=[*covered, pending])
    prior = HistoryHandoff(
        source_message_ids=tuple(message.id for message in inherited),
        source_digest=history_handoff_digest(inherited),
        text="The inherited rendering is too large.",
    )
    policy = worker_compaction_policy({"auto": "literal", "keep_recent": 1, "rolling_threshold_tokens": 7800,
                                       "rolling_tokenizer": "provider"})
    rolling = worker_rolling_policy({"compaction": policy})
    options = {"extra_messages": [pending, current_result], "history_handoff": prior}

    async def measure(messages):
        assert messages.count(pending) == 1 and current_result in messages
        text = "\n".join(message.content for message in messages)
        if prior.text not in text:
            assert historical.content in text and task in text
            rows = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
            optional_excerpt = any(row.get("head") or row.get("tail") for row in rows)
            return SimpleNamespace(
                input_tokens=32900 if optional_excerpt else tightest_input_tokens, context_window=32768,
            )
        tokens = 33411 if critique in messages else 33000
        return SimpleNamespace(input_tokens=tokens, context_window=32768)

    cut = await _prepare_cut(session, rolling, None, task, "Continue.", options, worker=True, native_tokenizer=measure)
    assert cut["before_tokens"] == 33411 and cut["after_tokens"] == tightest_input_tokens
    assert cut["source_ids"] == [message.id for message in covered]
    assert cut["source_digest"] == history_handoff_digest(covered)
    assert cut["retain_assignment"] is True
    assert prior.text not in cut["text"]
    assert valid_rolling_cut({**cut, "step": 2, "store": "a" * 64}, rolling, None, worker=True)
