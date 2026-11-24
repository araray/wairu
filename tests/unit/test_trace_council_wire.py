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
        for exchange, remainder in ((1, 1), (2, 0)):
            policy.http_body_observer(SimpleNamespace(
                attempt_id="b" * 32, exchange=exchange, direction="request", offset=0, data=data,
            ))
            assert policy.http_observer(SimpleNamespace(
                request_id="c" * 32, attempt_id="b" * 32, sequence=exchange, dropped_before=0,
                elapsed_ns=exchange, exchange=exchange, phase="request", byte_count=len(data) + remainder, fragments=1,
            ))
    finally:
        recorder.close(0)
    saved = path.read_text()
    evidence = [record["council_wire_passages"] for line in saved.splitlines()
                if (record := json.loads(line))["kind"] == "provider.transport"]
    assert evidence == [
        {"state": "incomplete_body"},
        {"state": "observed", "wire_count": 1, "passages": [{"status": "matched", "position": 1}]},
    ]
    assert "fixture grant" not in saved
