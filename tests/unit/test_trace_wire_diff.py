"""Keep a retained wire comparison faithful to its selected requests."""

import json
import shlex
import time

import pytest
from typer.testing import CliRunner

from wairu.cli.main import app
from wairu.sessions import trace_wire_diff
from wairu.sessions.trace import inspect_trace_command


def _loader(monkeypatch, before, after, *, state="complete", expires_at=None):
    calls = []

    def load(path, selector, exchange, direction, **options):
        calls.append((path, selector, exchange, direction, options))
        raw = before if len(calls) % 2 else after
        return ({"run": "private-run", "attempt": int(selector), "exchange": exchange,
                 "state": "complete" if len(calls) % 2 else state,
                 "expires_at": expires_at if expires_at is not None else int(time.time()) + 60,
                 "retained": len(raw)}, raw)

    monkeypatch.setattr(trace_wire_diff, "_load_http_body", load)
    return calls


@pytest.mark.parametrize("api", ["chat", "responses", "messages"])
def test_wire_diff_keeps_the_call_while_identifying_changed_feedback(tmp_path, monkeypatch, api):
    identifier = "private-call-id"
    if api == "chat":
        original = {"role": "tool", "tool_call_id": identifier, "content": "private verbose feedback"}
        result = {**original, "content": "private excerpt"}
        call = {"role": "assistant", "tool_calls": [
            {"id": identifier, "type": "function", "function": {"name": "run_command", "arguments": "private args"}},
        ]}
    elif api == "responses":
        original = {"type": "function_call_output", "call_id": identifier, "output": "private verbose feedback"}
        result = {**original, "output": "private excerpt"}
        call = {"type": "function_call", "call_id": identifier, "name": "run_command", "arguments": "private args"}
    else:
        original = {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": identifier, "content": "private verbose feedback"},
        ]}
        result = {**original, "content": [{**original["content"][0], "content": "private excerpt"}]}
        call = {"role": "assistant", "content": [
            {"type": "tool_use", "id": identifier, "name": "run_command", "input": {"command": "private args"}},
        ]}
    field = "input" if api == "responses" else "messages"
    request = {field: [{"role": "user", "content": "private prompt"}, call, original],
               "tools": [{"name": "private-tool", "parameters": {"private-key": "first"}}],
               "private-setting": "before", "stream": True}
    retry = {**request, field: [{"role": "user", "content": "private prompt"}, call, result],
             "tools": [{"name": "private-tool", "parameters": {"private-key": "second"}}],
             "private-setting": "after"}
    calls = _loader(monkeypatch, json.dumps(request).encode(), json.dumps(retry).encode())
    path, continuation = tmp_path / "trace.jsonl", tmp_path / "later trace.jsonl"
    path.touch()
    continuation.touch()
    comparison = trace_wire_diff.inspect_wire_diff(path, "2.1", "1.2", against=continuation)
    assert [row[:4] for row in calls] == [(path, "2", 1, "request"), (continuation, "1", 2, "request")]
    assert comparison["state"] == "compared" and not comparison["bytes_equal"]
    assert comparison["fields"]["changed"] == {"known": sorted([field, "tools"]), "other": 1}
    assert comparison["tool_pairs"]["common_pairs"] == comparison["tool_pairs"]["unchanged_declarations"] == 1
    assert comparison["tool_pairs"]["unchanged_results"] == 0
    shrink = len("private excerpt") - len("private verbose feedback")
    delta = comparison["wire_size_delta"]
    assert delta["history_bytes"] == {"tool_results": shrink}
    assert delta["value_bytes"][field] == shrink
    assert sum(delta["value_bytes"].values()) + delta["json_framing_bytes"] == comparison["bytes"]["delta"]
    [change] = comparison["messages"]["changes"]
    assert (change["kind"], change["before"], change["after"]) == ("replace", [3, 3], [3, 3])
    assert comparison["tools"]["changes"][0]["before_labels"] == {"custom_tool": 1}
    text = trace_wire_diff.format_wire_diff(comparison)
    assert "Native tool pairs · 1 → 1" in text
    assert "private" not in json.dumps(comparison) and "private" not in text
    inventory = trace_wire_diff.inspect_wire_tools(path, "2.1")
    assert inventory["state"] == "readable" and inventory["message_field"] == field
    assert inventory["catalog"]["entries"] == [{"position": 1, "name": "private-tool", "type": None}]
    [pair] = inventory["history"]["entries"]
    assert pair["state"] == "paired" and pair["call_id"] == identifier
    expected_call = {"message": 2, "name": "run_command"}
    expected_result = {"message": 3}
    if api == "chat":
        expected_call["tool_calls"] = 1
    elif api == "messages":
        expected_call["content"] = expected_result["content"] = 1
    assert pair["calls"] == [expected_call] and pair["results"] == [expected_result]
    assert "private args" not in json.dumps(inventory) and "private verbose feedback" not in json.dumps(inventory)
    if api == "chat":
        calls.clear()
        result = CliRunner().invoke(app, ["trace", "wire-diff", str(path), "2.1", "1.2", "--against",
                                          str(continuation), "--tree"])
        assert result.exit_code == 0 and result.output.strip() == text
        assert inspect_trace_command(shlex.join(["wire-diff", str(path), "2.1", "1.2", "--against",
                                                 str(continuation)])) == text
        args = ["wire-tools", str(path), "2.1"]
        expected = trace_wire_diff.format_wire_tools(inventory)
        result = CliRunner().invoke(app, ["trace", *args, "--tree"])
        assert result.exit_code == 0 and result.output.strip() == expected
        calls.clear()
        assert inspect_trace_command(shlex.join(args)) == expected


def test_byte_equality_and_structure_preserve_json_numbers_and_object_order(tmp_path, monkeypatch):
    path = tmp_path / "trace.jsonl"
    left = b'{"input":"x","temperature":9007199254740993.0}'
    right = b'{"temperature":9007199254740993.00, "input": "x"}'
    calls = _loader(monkeypatch, left, right)
    equal = trace_wire_diff.inspect_wire_diff(path, "1.1", "1.2")
    assert equal["json_equal"] and not equal["bytes_equal"]
    assert calls[1][-1] == {"expected_run": "private-run"}
    _loader(monkeypatch, left, right.replace(b"993", b"992"))
    changed = trace_wire_diff.inspect_wire_diff(path, "1.1", "1.2")
    assert not changed["json_equal"] and changed["fields"]["changed"]["known"] == ["temperature"]


def test_unknown_partial_expired_and_ambiguous_requests_have_bounded_evidence(tmp_path, monkeypatch):
    path = tmp_path / "trace.jsonl"
    body = b'{"messages":[],"messages":[]}'
    _loader(monkeypatch, body, body)
    comparison = trace_wire_diff.inspect_wire_diff(path, "1.1", "1.2")
    assert comparison["state"] == "bytes_only" and comparison["bytes_equal"]
    _loader(monkeypatch, body, body, state="prefix")
    comparison = trace_wire_diff.inspect_wire_diff(path, "1.1", "1.2")
    assert comparison["state"] == "unavailable" and "bytes_equal" not in comparison
    _loader(monkeypatch, body, body, expires_at=0)
    comparison = trace_wire_diff.inspect_wire_diff(path, "1.1", "1.2")
    assert comparison["before"]["state"] == comparison["after"]["state"] == "expired"

    output = {"type": "function_call_output", "call_id": "reused"}
    call = {"type": "function_call", "call_id": "reused"}
    comparison = trace_wire_diff._compare_pairs([call, call, output], [output, call])
    assert comparison["before"]["ambiguous_ids"] == comparison["after"]["out_of_order"] == 1
    assert comparison["common_pairs"] == 0
    assert trace_wire_diff._compare_pairs([{}] * 513, []) == {"state": "row_limit"}
    with pytest.raises(ValueError, match=r"ATTEMPT\.EXCHANGE"):
        trace_wire_diff.inspect_wire_diff(path, "1.0", "1.2")


def test_wire_tools_reports_missing_duplicate_reversed_and_unidentified_calls(tmp_path, monkeypatch):
    def call(identifier):
        return {"type": "function_call", "call_id": identifier, "name": "private-function"}

    def result(identifier):
        return {"type": "function_call_output", "call_id": identifier, "output": "private output"}

    request = {"input": [
        result("orphan"), call("missing"), result("reversed"), call("reversed"),
        call("duplicate"), call("duplicate"), result("duplicate"), call(None),
        call("control\x1b"), result("control\x1b"),
    ], "tools": [{"name": f"tool-{index}"} for index in range(27)]}
    raw = json.dumps(request).encode()
    path = tmp_path / "capture"
    _loader(monkeypatch, raw, raw)
    inventory = trace_wire_diff.inspect_wire_tools(path, "1.1")
    assert inventory["catalog"]["entries"][14]["name"] == "tool-14" and inventory["catalog"]["total"] == 27
    history = inventory["history"]
    assert history["counts"] == {"missing_call": 1, "missing_result": 1, "out_of_order": 1, "ambiguous": 1, "paired": 1}
    assert history["unidentified"] == [{"kind": "declaration", "name": "private-function", "message": 8}]
    assert history["entries"][-1]["call_id"] is None
    text = trace_wire_diff.format_wire_tools(inventory)
    assert "ID withheld · paired" in text and "private output" not in text

    huge = json.dumps({"messages": [{"tool_calls": [{"id": "x"}] * 513}], "tools": [{}] * 513}).encode()
    _loader(monkeypatch, huge, huge)
    limited = trace_wire_diff.inspect_wire_tools(path, "1.1")
    assert limited["catalog"] == {"state": "row_limit", "total": 513}
    assert limited["history"] == {"state": "row_limit"}

    _loader(monkeypatch, raw, raw, expires_at=0)
    late = trace_wire_diff.inspect_wire_tools(path, "1.1")
    assert late["state"] == "expired" and "history" not in late and "catalog" not in late
