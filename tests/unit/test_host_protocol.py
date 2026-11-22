"""Exercise bounded framing and scoped cursor validation."""

import json
from io import BytesIO
from uuid import uuid4

from wairu.host.protocol import MAX_FRAME, serve_stdio
from wairu.host.service import HostService
from wairu.sessions.journal import SessionJournal


def _request(identifier, method, *, major=1, **params):
    return json.dumps({"v": major, "id": identifier, "method": method, "params": params}).encode() + b"\n"


def _responses(service, *frames):
    sink = BytesIO()
    serve_stdio(BytesIO(b"".join(frames)), sink, service)
    return [json.loads(line) for line in sink.getvalue().splitlines()]


HELLO = _request("hello", "hello", min_minor=0, max_minor=0)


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
