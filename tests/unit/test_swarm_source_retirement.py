import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from llmcore.context import HistoryHandoff
from llmcore.models import Message

from wairu.sessions.handoff_summary import json_line
from wairu.sessions.saved_text_reads import _saved_feedback
from wairu.sessions.swarm_source_retirement import (
    recent_source_projections,
    recorded_source_revisions,
    retire_handoff_sources,
    valid_source_retirement,
)
from wairu.sessions.trace_worker_handoff import handoff_source_ranges


def test_retirement_keeps_current_siblings_and_historical_archive(tmp_path):
    changed, current = tmp_path / "changed.txt", tmp_path / "current.txt"
    before, after = "sha256:" + "a" * 64, "sha256:" + "b" * 64
    cursor = {"path": str(changed), "expected_revision": before, "offset": 1, "limit": 9, "column_offset": 0}
    unaffected = {"path": str(current), "revision": before, "offset": 1, "limit": 1,
                  "total_lines": 1, "truncated": False, "lines": ["1|still current"]}
    archived = [{"source": "assistant", "role": "assistant", "calls": [
        {"id": "batch", "name": "read_file_ranges"}, {"id": "single", "name": "read_file_lines"},
    ]}, {"source": "batch", "role": "tool", "result_for": "batch", "numbered_ranges": [
        {"range": 1, "read_again": cursor, "retained_numbered_ranges": [{"offset": 9, "lines": ["9|stale"]}]},
        {"range": 2, "numbered_read": unaffected},
    ]}, {"source": "single", "role": "tool", "result_for": "single", "numbered_read_from": "batch",
         "read_again": cursor, "row_head": "1|stale preview"}]
    ids = tuple(item["source"] for item in archived)
    text = "\n".join(map(json_line, archived))
    original = HistoryHandoff(ids, "sha256:" + "c" * 64, text)
    projected, receipt = retire_handoff_sources(original, {changed: (after, 18), current: (before, 21)})
    proposal, batch, single = map(json.loads, projected.text.splitlines())
    assert original.text == text and projected.source_message_ids == ids
    assert proposal == archived[0]
    assert batch["numbered_ranges"] == [{"range": 1, "source_revision_superseded": True}, archived[1]["numbered_ranges"][1]]
    assert single == {"source": "single", "role": "tool", "result_for": "single", "source_revision_superseded": True}
    assert receipt["pages"] == 2 and receipt["edit_results"] == [18]
    assert valid_source_retirement(receipt, {18, 21}) and not valid_source_retirement(receipt, {21})
    assert handoff_source_ranges({"source_ids": ids, "text": projected.text}, tmp_path) == [
        {"path": "current.txt", "revision": before, "lines": [1, 1]},
    ]
    assert retire_handoff_sources(original, {changed: (before, 18)}) == (original, None)


def test_recorded_source_revisions_adopt_latest_approved_edit_even_with_reused_wire_id(tmp_path):
    path = str(tmp_path / "file.txt")
    old, new = "sha256:" + "a" * 64, "sha256:" + "b" * 64
    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE events (stream TEXT, seq INTEGER, command TEXT, kind TEXT, body TEXT)")

        def record(step, sequence, before, after, *, approved=True):
            events = [("approval.decided", {"approved": approved}),
                      ("effect.started", {"proof": {"path": path, "before": before, "after": after}}),
                      ("tool.result", {"step": step, "executed": True, "result": {
                          "success": True, "tool_name": "patch_file", "result": {"path": path, "revision": after},
                      }})]
            db.executemany("INSERT INTO events VALUES ('turn', ?, ?, ?, ?)", [
                (sequence + offset, f"{kind}/{step}/same-id", kind, json.dumps(body))
                for offset, (kind, body) in enumerate(events)
            ])

        record(0, 1, old, new)
        record(1, 4, new, old)
        record(2, 7, old, new, approved=False)
        assert recorded_source_revisions(db, "turn", 1) == {Path(path): (new, 3)}
        assert recorded_source_revisions(db, "turn", 3) == {Path(path): (old, 6)}
        assert recorded_source_revisions(db, "other-turn", 3) == {}


def test_recent_native_batch_retires_only_the_verified_changed_range(tmp_path):
    target = tmp_path / "edited.txt"
    before, after = "sha256:" + "a" * 64, "sha256:" + "b" * 64
    changed = {"path": str(target), "revision": before, "lines": ["1|old"]}
    unchanged = {"path": str(tmp_path / "other.txt"), "revision": before, "lines": ["1|unchanged"]}
    args = {"ranges": [{"path": "edited.txt"}, {"path": "other.txt"}]}
    request = Message(role="assistant", content="", tool_calls=[
        {"id": "pages", "type": "function", "function": {"name": "read_file_ranges", "arguments": json.dumps(args)}},
    ])
    execution = {"tool_name": "read_file_ranges", "success": True, "compact_range_feedback": True,
                 "result": {"results": [changed, unchanged]}}
    result = Message(role="tool", content=_saved_feedback(execution), tool_call_id="pages")
    key = (0, "pages")
    turn = SimpleNamespace(
        steps={0: {"request_id": request.id, "calls": [{"id": "pages", "name": "read_file_ranges", "arguments": args}]}},
        results={key: {"executed": True, "result": execution}}, result_sequences={key: 4},
        call_key=lambda step, call_id: (step, call_id),
    )
    current = {target: (after, 12)}
    [projected], proof = recent_source_projections(turn, [request, result], {}, current)
    assert projected.message_id == result.id and proof == {"pages": 1, "edit_results": [12], "read_results": [4]}
    assert json.loads(projected.text)["results"] == [
        {"source_revision_superseded": True, "read_current": {"path": str(target), "expected_revision": after}},
        unchanged,
    ]
    assert recent_source_projections(turn, [request, result], {"required_tool_result_ids": (result.id,)}, current) == ((), None)
    forged = result.model_copy(update={"content": result.content.replace("unchanged", "different")})
    assert recent_source_projections(turn, [request, forged], {}, current) == ((), None)
    turn.result_sequences[key] = 14
    assert recent_source_projections(turn, [request, result], {}, current) == ((), None)
