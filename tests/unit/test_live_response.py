"""Live previews stay scoped, private, bounded, and independent of the journal."""

import asyncio
import json
from uuid import uuid4

import pytest

from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions.journal import SessionJournal
from wairu.sessions.live_response import (
    MAX_LIVE_TEXT,
    VisibleResponse,
    live_response_supported,
    publish_live_response,
    record_live_text,
)


def test_live_filter_handles_split_reasoning_markers_and_word_boundaries():
    text = (
        "<THINKING>internal <think> nested </think> still hidden</thinking>"
        "Before GOAL_COMPLETE after. flag_GOAL_COMPLETE_TEST "
        "NEEDS_CLARIFICATION Review? \x1b\x00\nEnd."
    )
    expected = "Before  after. flag_GOAL_COMPLETE_TEST  Review? \nEnd."
    for split in range(len(text) + 1):
        stream = VisibleResponse()
        assert stream.feed(text[:split]) + stream.feed(text[split:]) == expected
    stream = VisibleResponse()
    assert "".join(map(stream.feed, text)) == expected
    assert stream.feed("<think>never ended") == ""


@pytest.mark.skipif(not live_response_supported(), reason="Linux peer credentials")
async def test_live_snapshot_is_scoped_windowed_volatile_and_attempt_bound(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace, turn = str(tmp_path), uuid4().hex
    service = HostService(journal, workspace, read_only=True)
    assert "session.live" in service.capabilities

    def append(seq, kind, body):
        journal.append(
            stream=turn, workspace=workspace, parent="owner", category="coding", expected_tail=seq - 1,
            command=str(seq), kind=kind, body=body,
        )

    append(1, "turn.opened", {"parent_session": "owner", "display_prompt": "Original prompt."})
    append(2, "attempt.started", {"completion": {"stream": True}})

    async def read(**params):
        return await asyncio.to_thread(service.call, "session.live", params)

    assert await read(turn_id=turn) == {"turn_id": turn, "attempt_seq": 2, "state": "unavailable"}
    prefix = "é😀" * (MAX_LIVE_TEXT // 4) + "End."
    async with publish_live_response(journal.path, turn, 2):
        record_live_text("<think>private draft</think>")
        assert (await read(anchor_turn_id=turn))["text"] == ""
        record_live_text(prefix)
        window = await read(turn_id=turn)
        assert window == await read(anchor_turn_id=turn)
        assert window["state"] == "streaming" and window["attempt_seq"] == 2
        raw = prefix.encode()
        assert 0 < window["offset"] and len(window["text"].encode()) <= MAX_LIVE_TEXT
        assert window["text"].encode() == raw[window["offset"]:]
        assert "private draft" not in json.dumps(window)
        with pytest.raises(HostError) as outside:
            await asyncio.to_thread(HostService(journal, "/other").call, "session.live", {"turn_id": turn})
        assert outside.value.error["code"] == "not_found"
        append(3, "attempt.settled", {"text": "Saved draft."})
        assert (await read(turn_id=turn))["state"] == "idle"
        append(4, "attempt.started", {"completion": {"stream": True}})
        assert await read(turn_id=turn) == {"turn_id": turn, "attempt_seq": 4, "state": "unavailable"}
    append(5, "turn.closed", {"response": "Saved answer."})
    assert (await read(anchor_turn_id=turn))["state"] == "idle"
    result = service.call("conversation.transcript", {"anchor_turn_id": turn})
    assert [record["text"] for record in result["records"]] == ["Original prompt.", "Saved answer."]
    assert not list(journal.path.parent.glob("*live*"))
