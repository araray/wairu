"""Qualify catalog comparison at the native HTTP observation boundary."""

import json
from types import SimpleNamespace

import pytest

from wairu.sessions.trace import TraceRecorder, inspect_trace
from wairu.sessions.trace_tool_catalog import WIRE_TOOL_CATALOG, make_tool_catalog_probe, validate_tool_catalog


def tool(name, parameters=None):
    return SimpleNamespace(name=name, parameters=parameters if parameters is not None else {"type": "object"})


@pytest.mark.parametrize("endpoint", ["chat_completions", "responses", "messages"])
def test_catalog_dispositions_across_native_tool_layouts(endpoint):
    first, second, third = (tool(name) for name in ("run_command", "read_file", "private_server_name"))
    probe = make_tool_catalog_probe(b"test-context-key", [first, second, third])

    def declaration(name, parameters):
        if endpoint == "messages":
            return {"name": name, "input_schema": parameters}
        if endpoint == "responses":
            return {"type": "function", "name": name, "parameters": parameters}
        return {"type": "function", "function": {"name": name, "parameters": parameters}}

    repeated = declaration(second.name, second.parameters)
    body = {
        "input" if endpoint == "responses" else "messages": [],
        "tools": [declaration(first.name, {"type": "object", "enum": ["private verifier"]}), repeated,
                  declaration("unknown_wire_tool", {}), repeated],
        "tool_choice": {"type": "tool" if endpoint == "messages" else "function", "name": first.name},
    }
    observed = probe(json.dumps(body).encode(), endpoint=endpoint)
    assert validate_tool_catalog(observed) == {
        "state": "observed", "host_count": 3, "wire_count": 4, "tool_choice": "named",
        "checks": [{"tool": "run_command", "status": "parameters_changed", "position": 1},
                   {"tool": "read_file", "status": "ambiguous"}, {"status": "absent"}],
        "additional_count": 1, "additional_positions": [3],
    }
    assert all(secret not in json.dumps(observed) for secret in (
        "private_server_name", "unknown_wire_tool", "private verifier",
    ))
    with pytest.raises(ValueError, match="position"):
        validate_tool_catalog({**observed, "additional_positions": [1]})
    with pytest.raises(ValueError, match="label"):
        validate_tool_catalog({**observed, "checks": [{**observed["checks"][0], "tool": third.name}, *observed["checks"][1:]]})
    assert probe(b'{"input":[],"input":[]}', endpoint=endpoint) == {"state": "unsupported_request"}
    assert probe(json.dumps(body).encode(), endpoint=None) == {"state": "unsupported_request"}


def test_complete_body_required_for_catalog_comparison(tmp_path):
    policy_type = pytest.importorskip("llmcore.routing.context_manifest").AttemptContextPolicy
    if "http_body_observer" not in policy_type.__dataclass_fields__:
        pytest.skip("Requires native request observation")

    def chat(*, attempt_observer, attempt_context):
        raise AssertionError("Fixture only calls the observation hooks")

    path = tmp_path / "tool-catalog.jsonl"
    recorder = TraceRecorder(path, provider_attempts=True, trace_context=True, trace_http=True)
    try:
        with recorder.attempt(0, 0, 0):
            policy = recorder.provider_options(chat, tool_catalog=())["attempt_context"]
            data = b'{"messages":[]}'
            for exchange, size in enumerate((len(data) + 1, len(data)), 1):
                policy.http_body_observer(SimpleNamespace(
                    attempt_id="a" * 32, exchange=exchange, direction="request", offset=0, data=data,
                    endpoint="chat_completions",
                ))
                assert policy.http_observer(SimpleNamespace(
                    request_id="b" * 32, attempt_id="a" * 32, sequence=exchange, dropped_before=0,
                    elapsed_ns=exchange, exchange=exchange, phase="request", byte_count=size, fragments=1,
                    endpoint="chat_completions",
                ))
    finally:
        recorder.close(0)
    saved = [row[WIRE_TOOL_CATALOG] for line in path.read_text().splitlines()
             if (row := json.loads(line))["kind"] == "provider.transport"]
    assert saved[0] == {"state": "incomplete_body"}
    assert saved[1] == {
        "state": "observed", "host_count": 0, "wire_count": 0, "tool_choice": "default",
        "checks": [], "additional_count": 0, "additional_positions": [],
    }
    summary = inspect_trace(path)
    [unlinked] = summary["unlinked_http_attempts"]
    assert [exchange["request"][WIRE_TOOL_CATALOG] for exchange in unlinked["exchanges"]] == saved
    assert "http_bodies" not in summary
