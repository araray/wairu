"""Exercise bounded framing and scoped cursor validation."""

import json
import sqlite3
from base64 import b64decode
from contextlib import asynccontextmanager
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, call
from uuid import uuid4

import pytest

from wairu.host.client import HostClient, HostConnectionError
from wairu.host.protocol import MAX_FRAME, HostError, serve_stdio
from wairu.host.service import HostService
from wairu.sessions.journal import SessionJournal
from wairu.sessions.turn_steering import (
    MAX_STEER_BYTES,
    MAX_STEERS_PER_TURN,
    bind_steering,
    queue_steering,
)


def _request(identifier, method, *, major=1, **params):
    return json.dumps({"v": major, "id": identifier, "method": method, "params": params}).encode() + b"\n"


def _responses(service, *frames):
    sink = BytesIO()
    serve_stdio(BytesIO(b"".join(frames)), sink, service)
    return [json.loads(line) for line in sink.getvalue().splitlines()]


HELLO = _request("hello", "hello", min_minor=0, max_minor=0)


async def test_provider_retry_reconnects_to_read_the_exact_receipt_without_authorizing_again(monkeypatch):
    turn = uuid4().hex
    client, successor = HostClient(None, None, 1), HostClient(None, None, 1)
    client.hello = {"capabilities": ["turn.provider_retry.receipt"]}
    receipt = {"turn_id": turn, "sequence": 8, "observed_sequence": 7, "http_read_timeout": 8}
    send = AsyncMock(side_effect=HostConnectionError("Reply lost"))
    read = AsyncMock(side_effect=[HostError("not_found", "Authorization has not committed"), receipt])
    monkeypatch.setattr(client, "call", send)
    monkeypatch.setattr(successor, "call", read)

    @asynccontextmanager
    async def reconnect():
        yield successor

    assert await client.authorize_provider_retry(turn, at=8, http_read_timeout=8, reconnect=reconnect) == receipt
    send.assert_awaited_once_with("turn.provider_retry.authorize", turn_id=turn, at=8, http_read_timeout=8)
    assert read.await_args_list == [call("turn.provider_retry.receipt", turn_id=turn, at=8, http_read_timeout=8)] * 2


async def test_provider_retry_without_a_saved_receipt_remains_unconfirmed(monkeypatch):
    turn = uuid4().hex
    client, successor = HostClient(None, None, 0.05), HostClient(None, None, 0.05)
    client.hello = {"capabilities": ["turn.provider_retry.receipt"]}
    send = AsyncMock(side_effect=HostConnectionError("Original reply lost"))
    read = AsyncMock(side_effect=HostError("not_found", "No matching authorization"))
    monkeypatch.setattr(client, "call", send)
    monkeypatch.setattr(successor, "call", read)

    @asynccontextmanager
    async def reconnect():
        yield successor

    with pytest.raises(HostConnectionError, match="Original reply lost"):
        await client.authorize_provider_retry(turn, at=7, reconnect=reconnect)
    send.assert_awaited_once_with("turn.provider_retry.authorize", turn_id=turn, at=7)
    read.assert_any_await("turn.provider_retry.receipt", turn_id=turn, at=7)


@pytest.mark.parametrize("category,finish", [
    ("darwin-headless", "darwin.completed"),
    ("darwin-interactive", "darwin.abandoned"),
])
def test_darwin_transcript_follows_public_bytes_and_native_cursors(tmp_path, category, finish):
    journal = SessionJournal(tmp_path / "journal")
    workspace, turn = str(tmp_path), uuid4().hex
    answer = "é" * 5000
    events = [
        ("darwin.opened", {"prompt": "PRIVATE_AUGMENTED_PROMPT", "display_prompt": "Show the result"}),
        ("darwin.checkpoint", {"response": "PRIVATE_DRAFT"}),
        (finish, {"response": answer}),
    ]
    for index, (kind, body) in enumerate(events):
        journal.append(stream=turn, workspace=workspace, category=category, parent="owner", expected_tail=index,
                       command=str(index), kind=kind, body=body)

    service = HostService(journal, workspace, read_only=True)
    prefix = service.call("session.transcript", {"turn_id": turn, "through_seq": 2})
    assert prefix["turn_state"] == "open" and prefix["next_after"] == 2
    assert [(row["seq"], row["text"]) for row in prefix["records"]] == [(1, "Show the result")]
    assert "PRIVATE_" not in json.dumps(prefix)
    with pytest.raises(HostError, match="No transcript text at this sequence"):
        service.call("session.transcript.text", {"turn_id": turn, "seq": 2})
    page = service.call("session.transcript", {"turn_id": turn, "after_seq": 2})
    [record] = page["records"]
    assert record["seq"] == 3 and record["engine"] == "darwin"
    if finish == "darwin.abandoned":
        assert page["turn_state"] == "archived" and record["kind"] == "turn.archived" and "text" not in record
        with pytest.raises(HostError, match="No transcript text at this sequence"):
            service.call("session.transcript.text", {"turn_id": turn, "seq": 3})
    else:
        assert page["turn_state"] == "closed" and record["kind"] == "turn.closed"
        chunk = service.call("session.transcript.text", {"turn_id": turn, "seq": 3, "offset": 8191, "limit": 10})
        assert b64decode(chunk["base64"]) == answer.encode()[8191:8201]
        assert record["text_bytes"] == len(answer.encode()) > len(record["text"].encode())


def test_negotiation_and_nonfatal_malformed_frames(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    replies = _responses(
        HostService(journal, str(tmp_path)),
        _request("early", "session.list"),
        _request("future", "hello", major=2, min_minor=0, max_minor=0),
        _request("later-minor", "hello", min_minor=1, max_minor=2),
        b'{"id":"duplicate","id":"other"}\n',
        b"\xff\n",
        HELLO,
        _request("unknown", "elsewhere"),
        _request("list", "session.list"),
    )
    assert [reply.get("error", {}).get("code") for reply in replies] == [
        "hello_required", "unsupported_version", "unsupported_version",
        "invalid_frame", "invalid_frame", None, "unknown_method", None,
    ]
    assert replies[5]["result"]["max_frame"] == MAX_FRAME
    assert replies[-1]["result"] == {"streams": []}
    assert not journal.path.exists()


def test_oversized_or_unterminated_frame_ends_connection(tmp_path):
    service = HostService(SessionJournal(tmp_path / "journal"), str(tmp_path))
    for frame in (b" " * MAX_FRAME + b"\n" + HELLO, b'{"v":1}'):
        hello, error = _responses(service, HELLO, frame)
        assert "result" in hello
        assert error["id"] is None and error["error"]["code"] == "invalid_frame"


def test_metadata_pages_enforce_scope_types_and_contiguous_cursors(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    own, foreign = uuid4().hex, uuid4().hex
    private = "test private message and result"
    for stream, scope, count in [(own, workspace, 3), (foreign, f"{workspace}/other", 1)]:
        for i in range(count):
            journal.append(
                stream=stream, category="coding", parent="owner", workspace=scope, expected_tail=i,
                command=f"test-{i}", kind="test-event", body={"output": private},
            )

    service = HostService(journal, workspace)
    _, first, second, third, outside, bad, override, ahead = _responses(
        service, HELLO,
        _request("first", "session.read", turn_id=own, limit=1),
        _request("second", "session.read", turn_id=own, after_seq=1, limit=2),
        _request("end", "session.read", turn_id=own, after_seq=3),
        _request("outside", "session.read", turn_id=foreign),
        _request("bad", "session.read", turn_id=own, limit=True),
        _request("override", "session.list", workspace=f"{workspace}/other"),
        _request("ahead", "session.read", turn_id=own, after_seq=4),
    )
    assert first["result"]["has_more"] and first["result"]["next_after"] == 1
    assert [row["seq"] for row in second["result"]["events"]] == [2, 3]
    assert third["result"] == {
        "events": [], "next_after": 3, "through_seq": 3, "stream_id": own, "has_more": False,
    }
    assert private not in json.dumps([first, second])
    assert outside["error"]["code"] == "not_found"
    assert bad["error"]["code"] == override["error"]["code"] == "invalid_params"
    assert ahead["error"]["code"] == "cursor_ahead" and ahead["error"]["through_seq"] == 3

    with journal.transaction(write=True) as db:
        db.execute("DELETE FROM events WHERE stream=? AND seq=2", (own,))
    _, missing = _responses(service, HELLO, _request("gap", "session.read", turn_id=own, after_seq=1))
    assert missing["error"]["code"] == "cursor_gone"


def test_headless_stop_controls_keep_scope_and_the_negotiated_transcript(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    own, foreign, command, cancel = (uuid4().hex for _ in range(4))
    for turn, root in ((own, workspace), (foreign, str(tmp_path / "different"))):
        journal.append(
            stream=turn, category="coding", parent="", workspace=root, expected_tail=0,
            command="open", kind="turn.opened", body={"version": 2, "prompt": "Operator task",
                "headless_cancellation": True, "headless_pause": True, "headless_steering": True},
        )
    service = HostService(journal, workspace)
    read_only = HostService(journal, workspace, read_only=True)
    assert "turn.pause.target" in read_only.capabilities and "turn.pause" not in read_only.capabilities
    assert read_only.call("turn.pause.target", {"turn_id": own}) == {"turn_id": own, "state": "ready", "at": 1}
    for host, target, at, reason in ((read_only, own, 1, "forbidden"), (service, foreign, 1, "not_found"),
                                     (service, own, 2, "conflict")):
        with pytest.raises(HostError) as exc:
            host.call("turn.pause", {"turn_id": target, "command_id": command, "at": at})
        assert exc.value.error["code"] == reason
    intent = {"turn_id": own, "command_id": command, "at": 1}
    paused = service.call("turn.pause", intent)
    assert paused["state"] == "paused" and paused["pause_seq"] == 2
    assert service.call("turn.pause", intent) == paused
    assert read_only.call("turn.pause.status", {"turn_id": own, "command_id": command}) == paused
    with pytest.raises(HostError, match="different cursor"):
        service.call("turn.pause", {**intent, "at": 2})
    assert read_only.call("session.transcript", {"turn_id": own})["turn_state"] == "open"
    records = read_only.call("session.transcript", {"turn_id": own, "include_headless": True})
    assert records["turn_state"] == "paused" and records["records"][-1]["kind"] == "turn.paused"
    assert command not in json.dumps(records)
    assert service.call("turn.cancel.target", {"turn_id": own}) == {"turn_id": own, "state": "ready", "at": 2}
    steering = service.call("turn.steer", {"turn_id": own, "at": 2, "command_id": uuid4().hex, "text": "Keep the saved result."})
    assert steering["state"] == "queued"
    cancelled = service.call("turn.cancel", {"turn_id": own, "command_id": cancel, "at": 2})
    assert cancelled["state"] == "stopped" and cancelled["headless"] is True
    assert read_only.call("turn.pause.status", {"turn_id": own, "command_id": command})["state"] == "superseded"
    recent = read_only.call("session.transcript", {"turn_id": own, "include_headless": True, "after_seq": 2})
    assert recent["turn_state"] == "cancelled" and recent["records"][0]["kind"] == "turn.cancelled"
    prefix = read_only.call("session.transcript", {"turn_id": own, "include_headless": True, "through_seq": 2})
    assert prefix == records


def test_transcript_projects_only_approved_fields_and_keeps_a_fixed_prefix(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace, turn, foreign = str(tmp_path), uuid4().hex, uuid4().hex
    service = HostService(journal, workspace, read_only=True)
    identifier = "1" * 64
    private = "private-system-tool-provider-content"
    large = "é😀" * 55_000
    events = [
        ("turn.opened", {"display_prompt": large, "prompt": private, "system_prompt": private}),
        ("attempt.settled", {"text": private, "calls": [{"arguments": private}]}),
        ("approval.requested", {"tool": "run_command", "request_id": identifier, "diff": private,
                                "step": 0, "call_id": "wire/id"}),
        ("approval.decided", {"request_id": identifier, "approved": True, "step": 0, "call_id": "wire/id"}),
        ("tool.result", {"executed": True, "step": 0, "result": {
            "call_id": "wire/id", "tool_name": "run_command", "success": True,
            "result": {"returncode": 2, "stdout": private},
        }}),
        ("archive.requested", {}),
        ("turn.archived", {}),
    ]

    def append(stream, scope, number, event):
        kind, body = event
        journal.append(
            stream=stream, category="coding", parent="owner", workspace=scope, expected_tail=number - 1,
            command=str(number), kind=kind, body=body,
        )

    append(foreign, f"{workspace}/foreign", 1, events[0])
    for seq, event in enumerate(events[:3], 1):
        append(turn, workspace, seq, event)

    _, first, no_scope, no_text_scope = _responses(
        service, HELLO,
        _request("first", "session.transcript", turn_id=turn, limit=1),
        _request("foreign", "session.transcript", turn_id=foreign),
        _request("foreign-text", "session.transcript.text", turn_id=foreign, seq=1),
    )
    first = first["result"]
    assert first["next_after"] == 1 and first["through_seq"] == 3
    [preview] = first["records"]
    expected = large.encode()
    assert preview["text_bytes"] == len(expected)
    assert expected.startswith(preview["text"].encode()) and len(preview["text"].encode()) <= 8192
    assert no_scope["error"]["code"] == no_text_scope["error"]["code"] == "not_found"
    assert "session.transcript" in service.capabilities

    for seq, event in enumerate(events[3:], 4):
        append(turn, workspace, seq, event)
    _, sparse, approval, rest, missing, ahead = _responses(
        service, HELLO,
        _request("sparse", "session.transcript", turn_id=turn, after_seq=1, through_seq=3, limit=1),
        _request("approval", "session.transcript", turn_id=turn, after_seq=2, through_seq=3),
        _request("rest", "session.transcript", turn_id=turn, after_seq=3),
        _request("missing", "session.transcript.text", turn_id=turn, seq=2),
        _request("ahead", "session.transcript", turn_id=turn, through_seq=8),
    )
    assert sparse["result"]["records"] == [] and sparse["result"]["next_after"] == 2
    [request] = approval["result"]["records"]
    assert request["request_id"] == identifier and request["tool"] == "run_command"
    assert approval["result"]["turn_state"] == "open" and not approval["result"]["has_more"]
    decision, result, archiving, archived = rest["result"]["records"]
    assert decision["approved"] is True and result["state"] == "failed"
    assert decision["step"] == result["step"] == 0 and result["call_id"] == "wire/id"
    assert (archiving["kind"], archived["kind"], rest["result"]["turn_state"]) == (
        "archive.requested", "turn.archived", "archived",
    )
    assert private not in json.dumps([first, sparse, approval, rest, missing])
    assert missing["error"]["code"] == "not_found"
    assert ahead["error"]["code"] == "cursor_ahead"
    assert ahead["error"]["through_seq"] == len(events)

    offset, collected = 0, bytearray()
    while offset is not None:
        _, response = _responses(service, HELLO, _request(
            "exact", "session.transcript.text", turn_id=turn, seq=1, offset=offset, limit=65_535,
        ))
        page = response["result"]
        assert page["offset"] == offset and page["text_bytes"] == len(expected)
        collected.extend(b64decode(page["base64"], validate=True))
        offset = page["next_offset"]
    assert collected == expected

    with journal.transaction(write=True) as db:
        db.execute("DELETE FROM events WHERE stream=? AND seq=2", (turn,))
    _, gap = _responses(service, HELLO, _request("gap", "session.transcript", turn_id=turn))
    assert gap["error"]["code"] == "cursor_gone"


def test_transcript_replays_only_visible_text_from_settled_streamed_tool_rounds(tmp_path):
    from wairu.sessions.transcript_tool_text import settled_tool_texts

    journal = SessionJournal(tmp_path / "journal")
    workspace, turn = str(tmp_path), uuid4().hex
    expected = "é😀" * 2_000
    tool_round = {
        "step": 0, "stream_finish_reason": "tool_calls",
        "text": f"<thinking>hidden reasoning</thinking>{expected}<thi",
        "calls": [{"arguments": "private tool arguments"}],
    }
    events = [
        ("turn.opened", {"parent_session": "owner", "prompt": "Review this file"}),
        ("attempt.started", {"step": 0}),
        ("attempt.settled", tool_round),
        ("attempt.started", {"step": 1}),
        ("attempt.reconciled", {**tool_round, "step": 1, "attempt_sequence": 4, "text": "Checking one more file."}),
        ("attempt.started", {"step": 2}),
        ("attempt.settled", {"step": 2, "text": "Buffered tool text", "calls": tool_round["calls"]}),
        ("attempt.reconciled", {**tool_round, "step": 3, "attempt_sequence": 4, "text": "Unbound tool text"}),
        ("turn.closed", {"response": "Done"}),
    ]
    for index, (kind, body) in enumerate(events):
        journal.append(
            stream=turn, category="coding", parent="owner", workspace=workspace, expected_tail=index,
            command=str(index), kind=kind, body=body,
        )

    service = HostService(journal, workspace, read_only=True)
    hello, old, new, conversation, old_text, bad_text, first, last = _responses(
        service, HELLO,
        _request("old", "session.transcript", turn_id=turn),
        _request("new", "session.transcript", turn_id=turn, include_tool_text=True),
        _request("conversation", "conversation.transcript", anchor_turn_id=turn, include_tool_text=True),
        _request("old-text", "session.transcript.text", turn_id=turn, seq=3),
        _request("bad-text", "session.transcript.text", turn_id=turn, seq=8, include_tool_text=True),
        _request("first", "session.transcript.text", turn_id=turn, seq=3, limit=3, include_tool_text=True),
        _request("last", "session.transcript.text", turn_id=turn, seq=3, offset=3, include_tool_text=True),
    )
    assert hello["result"]["transcript_tool_text"] == 1
    assert [row["seq"] for row in old["result"]["records"]] == [1, 9]
    assert old["result"]["next_after"] == new["result"]["next_after"] == 9
    opened, streamed, reconciled, closed = rows = new["result"]["records"]
    assert (opened["kind"], streamed["kind"], reconciled["kind"], closed["kind"]) == (
        "turn.opened", "assistant.tool_text", "assistant.tool_text", "turn.closed",
    )
    assert (streamed["seq"], streamed["attempt_seq"], streamed["step"]) == (3, 2, 0)
    assert (reconciled["seq"], reconciled["attempt_seq"], reconciled["step"]) == (5, 4, 1)
    assert reconciled["text"] == "Checking one more file."
    assert streamed["text_bytes"] == len(expected.encode())
    assert expected.startswith(streamed["text"]) and 0 < len(streamed["text"].encode()) <= 8192
    assert conversation["result"]["records"] == [row | {"position": row["seq"], "turn_id": turn} for row in rows]
    assert old_text["error"]["code"] == bad_text["error"]["code"] == "not_found"
    assert first["result"]["next_offset"] == 3 and last["result"]["next_offset"] is None
    assert b"".join(b64decode(reply["result"]["base64"], validate=True) for reply in (first, last)) == expected.encode()
    assert "private tool arguments" not in json.dumps([new, conversation])

    with journal.transaction() as db:
        [streamed, reconciled] = settled_tool_texts(db, workspace, [turn])[turn]
    assert (streamed["text"], reconciled["text"]) == (expected, "Checking one more file.")


def test_transcript_page_stops_at_the_wire_budget_and_advances(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace, turn = str(tmp_path), uuid4().hex
    for seq in range(1, 101):
        journal.append(
            stream=turn, workspace=workspace, parent="owner", category="coding",
            expected_tail=seq - 1, command=str(seq), kind="approval.requested",
            body={"tool": "😀" * 256, "call_id": "😀" * 512, "request_id": "1" * 64, "step": seq},
        )
    service = HostService(journal, workspace)
    seqs, cursor = [], 0
    while cursor < 100:
        _, response = _responses(
            service, HELLO, _request("budget", "session.transcript", turn_id=turn, after_seq=cursor, limit=100),
        )
        page = response["result"]
        assert cursor < page["next_after"] < 100 or (cursor > 0 and page["next_after"] == 100)
        seqs.extend(record["seq"] for record in page["records"])
        cursor = page["next_after"]
    assert seqs == list(range(1, 101))


def test_steering_is_projected_at_close_and_fits_on_its_own_wire_page(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace, turn = str(tmp_path), uuid4().hex
    service = HostService(journal, workspace, read_only=True)
    scope = {"stream": turn, "workspace": workspace, "parent": "owner", "category": "coding"}
    large = "\x01" * 8192
    journal.append(**scope, expected_tail=0, command="open", kind="turn.opened", body={
        "parent_session": "owner", "display_prompt": large, "attached_steering": True,
    })
    messages = [{"command_id": uuid4().hex, "text": str(i) + "\x01" * (MAX_STEER_BYTES - 1)}
                for i in range(MAX_STEERS_PER_TURN)]
    for message in messages:
        queue_steering(journal, workspace, turn, message["command_id"], 1, message["text"])
    receipts = SimpleNamespace(workspace=workspace, id=turn, tail=1)
    journal.append(**scope, expected_tail=1, command="admit", kind="attempt.started",
                   body={"step": 0, "steering": messages},
                   before_insert=lambda db: bind_steering(db, receipts, 0, messages))
    journal.append(**scope, expected_tail=2, command="settle", kind="attempt.reconciled", body={"step": 0})
    journal.append(**scope, expected_tail=3, command="close", kind="turn.closed", body={"response": large})

    _, pinned, first, last, conversation = _responses(
        service, HELLO,
        _request("pinned", "conversation.transcript", anchor_turn_id=turn, through_position=3),
        _request("first", "session.transcript", turn_id=turn),
        _request("last", "session.transcript", turn_id=turn, after_seq=3),
        _request("conversation", "conversation.transcript", anchor_turn_id=turn, after_position=3),
    )
    [opened] = first["result"]["records"]
    assert pinned["result"]["records"] == [opened | {"position": 1, "turn_id": turn}]
    assert "steering" not in opened
    assert first["result"]["next_after"] == 3 and first["result"]["has_more"]
    [closed] = last["result"]["records"]
    at = journal.events(workspace, "coding", turn, after=2, limit=1)[0]["at"]
    assert closed["steering"] == [entry | {"timestamp": at} for entry in messages]
    assert closed["text"] == large and last["result"]["next_after"] == 4 and not last["result"]["has_more"]
    assert conversation["result"]["records"] == [closed | {"position": 4, "turn_id": turn}]


def test_conversation_positions_survive_legacy_upgrade_and_keep_scope(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace, one, two, foreign, sibling, headless = (str(tmp_path), *(uuid4().hex for _ in range(5)))
    service = HostService(journal, workspace, read_only=True)

    def add(turn, seq, kind, body, *, parent="owner", root=workspace):
        journal.append(
            stream=turn, workspace=root, parent=parent, category="coding", expected_tail=seq - 1,
            command=str(seq), kind=kind, body=body,
        )

    add(one, 1, "turn.opened", {"parent_session": "owner", "display_prompt": "First prompt"})
    add(foreign, 1, "turn.opened", {"parent_session": "owner", "prompt": "Foreign prompt"}, root=workspace + "/other")
    add(sibling, 1, "turn.opened", {"parent_session": "other", "prompt": "Sibling prompt"}, parent="other")
    add(headless, 1, "turn.opened", {"prompt": "Headless prompt"}, parent="")
    add(one, 2, "attempt.started", {"system": "Hidden provider data"})
    add(one, 3, "turn.closed", {"response": "First answer"})
    # The original schema and its raw insert statement still work. Start a
    # reader before the additive index exists, then keep its old fence.
    with sqlite3.connect(journal.path) as db:
        db.execute("DROP TRIGGER index_coding_conversation_event")
        db.execute("DROP TABLE coding_conversation_events")

    def page(anchor=one, **params):
        return _responses(service, HELLO, _request(
            "conversation", "conversation.transcript", anchor_turn_id=anchor, **params,
        ))[1]

    first = page(limit=1)["result"]
    assert first["through_position"] == 3 and first["next_after"] == 1
    assert first["records"][0]["text"] == "First prompt"
    for anchor in (foreign, headless):
        assert page(anchor)["error"]["code"] == "not_found"
    with sqlite3.connect(journal.path) as db:
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name='coding_conversation_events'").fetchone()

    add(two, 1, "turn.opened", {"parent_session": "owner", "display_prompt": "Second prompt"})
    add(two, 1, "turn.opened", {"parent_session": "owner", "display_prompt": "Second prompt"})
    with pytest.raises(RuntimeError, match="rollback"):
        with journal.transaction(write=True) as db:
            journal.append_in_transaction(
                db, stream=two, workspace=workspace, parent="owner", category="coding", expected_tail=1,
                command="rolled-back", kind="turn.closed", body={"response": "Discarded"},
            )
            raise RuntimeError("rollback")
    with sqlite3.connect(journal.path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
        db.execute(
            "INSERT INTO events VALUES (?,2,'old-command','old-digest','turn.closed','early',?)",
            (two, json.dumps({"response": "Second answer"})),
        )
        db.execute("UPDATE streams SET tail=2 WHERE id=?", (two,))
    with sqlite3.connect(journal.path) as db:
        db.execute("VACUUM")

    old = page(after_position=1, through_position=3)["result"]
    assert [(row["position"], row["turn_id"], row["seq"], row["text"]) for row in old["records"]] == [
        (3, one, 3, "First answer"),
    ]
    assert not old["has_more"] and old["next_after"] == 3
    suffix = page(two, after_position=old["next_after"])["result"]
    assert [(row["position"], row["turn_id"], row["seq"], row["text"]) for row in suffix["records"]] == [
        (4, two, 1, "Second prompt"), (5, two, 2, "Second answer"),
    ]
    assert suffix["anchor_turn_id"] == two and suffix["through_position"] == suffix["next_after"] == 5
    assert page(after_position=6)["error"] == {
        "code": "cursor_ahead", "message": "Cursor is ahead of the committed conversation", "through_position": 5,
    }
    assert page(after_position=3, through_position=2)["error"]["code"] == "invalid_params"
    with sqlite3.connect(journal.path) as db:
        db.execute("DELETE FROM events WHERE stream=? AND seq=2", (one,))
    assert page(after_position=1)["error"]["code"] == "cursor_gone"


def test_mixed_conversation_positions_survive_backfill_without_renumbering_lite(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    first, darwin, last, foreign, detached = (uuid4().hex for _ in range(5))
    service = HostService(journal, workspace, read_only=True)

    def add(turn, seq, kind, body, *, category="coding", parent="owner", root=workspace):
        journal.append(stream=turn, workspace=root, category=category, parent=parent, expected_tail=seq - 1,
                       command=str(seq), kind=kind, body=body)

    add(first, 1, "turn.opened", {"parent_session": "owner", "display_prompt": "First Lite prompt"})
    add(first, 2, "turn.closed", {"response": "First Lite answer"})
    add(darwin, 1, "darwin.opened", {"display_prompt": "Darwin prompt"}, category="darwin-interactive")
    add(darwin, 2, "darwin.checkpoint", {"draft": "PRIVATE_DRAFT"}, category="darwin-interactive")
    add(darwin, 3, "darwin.completed", {"response": "Darwin answer"}, category="darwin-interactive")
    add(foreign, 1, "darwin.opened", {"prompt": "FOREIGN"}, category="darwin-interactive", root=workspace + "/other")
    add(detached, 1, "darwin.opened", {"prompt": "HEADLESS"}, category="darwin-headless", parent="")

    # Simulate a journal from the previous installed wheel while keeping the Lite coordinate table.
    with sqlite3.connect(journal.path) as db:
        db.execute("DROP TRIGGER index_mixed_conversation_event")
        db.execute("DROP TABLE mixed_conversation_events")
    mixed = {"anchor_turn_id": darwin, "include_darwin": True}
    prefix = service.call("conversation.transcript", mixed)
    assert prefix["include_darwin"] and prefix["through_position"] == 5
    assert [(row["position"], row["turn_id"], row["seq"]) for row in prefix["records"]] == [
        (1, first, 1), (2, first, 2), (3, darwin, 1), (5, darwin, 3),
    ]
    assert prefix["records"][-1]["engine"] == "darwin"
    assert all(word not in json.dumps(prefix) for word in ("PRIVATE_DRAFT", "FOREIGN", "HEADLESS"))
    with sqlite3.connect(journal.path) as db:
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name='mixed_conversation_events'").fetchone()

    add(last, 1, "turn.opened", {"parent_session": "owner", "display_prompt": "Last Lite prompt"})
    with sqlite3.connect(journal.path) as db:
        db.execute("VACUUM")
    assert service.call("conversation.transcript", {**mixed, "through_position": 5}) == prefix
    suffix = service.call("conversation.transcript", {**mixed, "after_position": 5})
    assert [(row["position"], row["text"]) for row in suffix["records"]] == [(6, "Last Lite prompt")]
    lite = service.call("conversation.transcript", {"anchor_turn_id": first})
    assert [(row["position"], row["text"]) for row in lite["records"]] == [
        (1, "First Lite prompt"), (2, "First Lite answer"), (3, "Last Lite prompt"),
    ]
    result = service.call("conversation.transcript.text", {**mixed, "position": 5})
    assert result["include_darwin"] and result["turn_id"] == darwin and result["seq"] == 3
    assert b64decode(result["base64"]) == b"Darwin answer"
    for rejected in (foreign, detached):
        with pytest.raises(HostError, match="Unknown recorded interactive turn"):
            service.call("conversation.transcript", {**mixed, "anchor_turn_id": rejected})
    with pytest.raises(HostError, match="No transcript text"):
        service.call("conversation.transcript.text", {**mixed, "position": 4})
