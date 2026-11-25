"""Exercise boundaries that must not imply an exact HTTP passage match."""

import json
from types import SimpleNamespace

import pytest

from wairu.sessions.trace_council_wire import make_wire_probe, validate_wire_passages


def test_wire_passages_refuse_ambiguous_slots_and_distinguish_missing_grants():
    passage = {"entry_id": "first", "source": "evidence.md", "text": "original", "start": 0, "end": 8}
    brief = {"question": "Proceed?", "options": ["yes", "no"], "source_passages": [passage]}
    probe = make_wire_probe(b"fixture-context-key", json.dumps(brief), 1)

    def request(query):
        return json.dumps({"messages": [{"role": "user", "content": query}]}).encode()

    assert probe(request(json.dumps({**brief, "question": "Different decision?"}))) == {"state": "unrecognized_brief"}
    assert probe(request('{"question":"Proceed?","question":"Proceed?","options":["yes","no"]}')) == {
        "state": "unsupported_request",
    }
    assert probe(request(json.dumps({**brief, "source_passages": [passage, {**passage, "text": "duplicate"}]}))) == {
        "state": "observed", "wire_count": 2, "passages": [{"status": "ambiguous"}],
    }
    assert probe(request(json.dumps({"question": brief["question"], "options": brief["options"]}))) == {
        "state": "observed", "wire_count": 0, "passages": [{"status": "absent"}],
    }
    with pytest.raises(ValueError, match="position"):
        validate_wire_passages({
            "state": "observed", "wire_count": 1,
            "passages": [{"status": "matched", "position": 1}, {"status": "changed", "position": 1}],
        })


@pytest.mark.parametrize(("endpoint", "field", "block_type"), [
    ("chat_completions", "messages", "text"),
    ("messages", "messages", "text"),
    ("responses", "input", "input_text"),
])
def test_wire_probes_match_one_endpoint_specific_user_text_slot(endpoint, field, block_type):
    passages = [{"entry_id": name, "text": name} for name in ("first", "second", "third")]
    brief = {"question": "Proceed?", "options": ["yes", "no"], "source_passages": passages}
    probe = make_wire_probe(b"fixture-context-key", json.dumps(brief), 3)
    edited = {**brief, "source_passages": [{**passages[1], "text": "modified"}, passages[0]]}
    [first, second] = [json.dumps(value) for value in (brief, edited)]
    block = {"type": block_type, "text": second}
    user = {"role": "user", "content": [block]}

    def observe(request):
        return probe(json.dumps(request).encode(), endpoint=endpoint)

    assert observe({field: [user]}) == {
        "state": "observed", "wire_count": 2, "passages": [
            {"status": "matched", "position": 2}, {"status": "changed", "position": 1}, {"status": "absent"},
        ],
    }
    for mixed in ([user, {**user, "content": first}], [{**user, "content": [block, block]}],
                  [{**user, "content": [{"type": "audio", "text": first}]}]):
        assert observe({field: mixed}) == {"state": "unsupported_request"}
    assert observe({"messages": [user], "input": [user]}) == {"state": "unsupported_request"}
    if endpoint == "responses":
        assert observe({"input": first})["passages"] == [
            {"status": "matched", "position": position} for position in range(1, 4)
        ]
        assert observe({"input": [{**user, "type": "function_call_output"}]}) == {"state": "unsupported_request"}


def test_a_parseable_request_prefix_does_not_prove_a_passage_match(tmp_path):
    from wairu.sessions.trace import TraceRecorder

    context = pytest.importorskip("llmcore.routing.context_manifest")
    if "http_body_observer" not in context.AttemptContextPolicy.__dataclass_fields__:
        pytest.skip("Requires the bounded native HTTP body callback")

    def chat(*, attempt_observer, attempt_context):
        raise AssertionError("The observer fixture never sends a provider request")

    path = tmp_path / "council.jsonl"
    brief = json.dumps({
        "question": "Proceed?", "options": ["yes", "no"],
        "source_passages": [{"entry_id": "first", "text": "fixture grant"}],
    })
    data = json.dumps({"messages": [{"role": "user", "content": brief}]}).encode()
    recorder = TraceRecorder(path, council_id="a" * 32, provider_attempts=True, trace_context=True, trace_http=True)
    try:
        options = recorder.provider_options(
            chat, council_inputs=({"passage_count": 1}, "Review independently.", brief),
            participant="seat", round=1, brief_revision=1, seat=1, attempt=1,
        )
        policy = options["attempt_context"]
        for exchange, (remainder, body_endpoint, metadata_endpoint) in enumerate([
            (1, None, None),
            (0, None, None),
            (0, None, "chat_completions"),
            (0, "messages", "chat_completions"),
            (0, None, "messages"),
            (0, "messages", "messages"),
        ], 1):
            policy.http_body_observer(SimpleNamespace(
                attempt_id="b" * 32, exchange=exchange, direction="request", offset=0, data=data,
                endpoint=body_endpoint,
            ))
            assert policy.http_observer(SimpleNamespace(
                request_id="c" * 32, attempt_id="b" * 32, sequence=exchange, dropped_before=0,
                elapsed_ns=exchange, exchange=exchange, phase="request", byte_count=len(data) + remainder, fragments=1,
                endpoint=metadata_endpoint,
            ))
    finally:
        recorder.close(0)
    saved = path.read_text()
    evidence = [record["council_wire_passages"] for line in saved.splitlines()
                if (record := json.loads(line))["kind"] == "provider.transport"]
    matched = {"state": "observed", "wire_count": 1, "passages": [{"status": "matched", "position": 1}]}
    assert evidence == [
        {"state": "incomplete_body"},
        matched, matched, {"state": "unsupported_request"}, {"state": "unsupported_request"}, matched,
    ]
    assert "fixture grant" not in saved
