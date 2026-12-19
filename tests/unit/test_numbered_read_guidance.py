"""Follow only the continuation of a visible, clipped native source page."""

import json
from types import SimpleNamespace

import pytest

from wairu.plugins.line_reader import snapshot_line_page
from wairu.sessions.numbered_read_guidance import guide_numbered_read_request, numbered_read_guidance_options
from wairu.sessions.tool_dispatch import format_tool_result_content


def test_numbered_read_guidance_keeps_native_tool_feedback_and_uses_an_advertised_reader(tmp_path):
    path = tmp_path / "settings.txt"
    lines = ["café; mode=x; enabled=true; retained"]
    revision = "sha256:" + "a" * 64
    initial = snapshot_line_page(path, lines, revision, 1, 1, 0, 22)
    suffix = snapshot_line_page(path, lines, revision, 1, 1, 20, 22)

    def receipt(page, call):
        result = {"file_page": True, "tool_name": "read_file_lines", "success": True, "result": page}
        message = SimpleNamespace(id=call, role="tool", tool_call_id=call, content=format_tool_result_content(
            json.loads(json.dumps(result, sort_keys=True)),
        ))
        return {"executed": True, "result": result}, message

    first, first_message = receipt(initial, "first")
    last, last_message = receipt(suffix, "last")
    turn = SimpleNamespace(workspace=str(tmp_path), results={"first": first, "last": last}, step_scoped=True,
                           opened={}, call_key=lambda step, call: call)
    line_tool = SimpleNamespace(name="read_file_lines", parameters={"properties": {
        key: {} for key in initial["next_read"]
    }})
    range_tool = SimpleNamespace(name="read_file_ranges", parameters={"properties": {"ranges": {}}})
    options = {"extra_messages": [first_message], "required_tool_result_ids": ("first",),
               "tools": [line_tool], "request_guidance": "Keep checking the setting."}
    guidance = guide_numbered_read_request(turn, 1, options)
    cue = guidance["request_guidance"].splitlines()[2]
    assert guidance["extra_messages"] is options["extra_messages"]
    assert guidance["request_guidance"].startswith("Keep checking the setting.\n\n")
    assert "call read_file_lines" in cue
    arguments = json.loads(cue.split("continuation arguments: ", 1)[1])
    assert arguments == {**initial["next_read"], "path": path.name}
    ranged = guide_numbered_read_request(turn, 1, {**options, "tools": [range_tool]})
    assert '"ranges":[' in ranged["request_guidance"] and "call read_file_ranges" in ranged["request_guidance"]

    hidden = {**options, "required_staged_tool_result_projections": [SimpleNamespace(message_id="first")]}
    completed = {**options, "extra_messages": [first_message, last_message],
                 "required_tool_result_ids": ("first", "last")}
    unavailable = {**options, "tools": []}
    shortened = {**options, "extra_messages": [SimpleNamespace(**{
        **vars(first_message), "content": first_message.content + " changed",
    })]}
    for omitted in (hidden, completed, unavailable, shortened):
        assert guide_numbered_read_request(turn, 1, omitted) is omitted


def test_numbered_read_guidance_policy():
    assert numbered_read_guidance_options({}) == {"numbered_read_guidance": 2}
    assert numbered_read_guidance_options({"numbered_page_guidance": False}) == {"numbered_read_guidance": 1}
    assert numbered_read_guidance_options({"numbered_read_guidance": False}) == {}
    with pytest.raises(ValueError, match="must be a boolean"):
        numbered_read_guidance_options({"numbered_read_guidance": 1})
    with pytest.raises(ValueError, match="must be a boolean"):
        numbered_read_guidance_options({"numbered_page_guidance": "false"})


def test_numbered_page_guidance_batches_only_unseen_continuations(tmp_path):
    lines = ["abcdefgh", "ijklmnop", "qrstuvwx", "yzabcdef"]
    revision = "sha256:" + "f" * 64
    pages = [snapshot_line_page(tmp_path / path, lines, revision, 1, 4, 0, 21)
             for path in ("a.py", "b.py", "c.py")]
    covered = snapshot_line_page(tmp_path / "a.py", lines, revision, 3, 2, 0, 40)
    execution = {"tool_name": "read_file_ranges", "success": True, "classify_source_ranges": True,
                 "compact_range_feedback": True, "result": {"results": [*pages, covered]}}
    message = SimpleNamespace(id="call", role="tool", tool_call_id="call",
                              content=format_tool_result_content(json.loads(json.dumps(execution, sort_keys=True))))
    turn = SimpleNamespace(workspace=str(tmp_path), results={"call": {"executed": True, "result": execution}},
                           step_scoped=True, opened={"numbered_read_guidance": 2}, call_key=lambda step, call: call)
    range_tool = SimpleNamespace(name="read_file_ranges", parameters={"properties": {"ranges": {}}})
    options = {"extra_messages": [message], "required_tool_result_ids": ("call",), "tools": [range_tool]}

    guidance = guide_numbered_read_request(turn, 1, options)
    cue = guidance["request_guidance"].split("continuation arguments: ", 1)[1]
    assert json.loads(cue) == {"ranges": [{**page["next_read"], "path": path}
                                        for page, path in zip(pages[1:], ("b.py", "c.py"), strict=True)]}
    assert guidance["extra_messages"] is options["extra_messages"]
    turn.opened["numbered_read_guidance"] = 1
    assert guide_numbered_read_request(turn, 1, options) is options
