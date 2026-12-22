"""Exercise boundaries that must not imply an exact HTTP passage match."""

import json
from types import SimpleNamespace

import pytest

from wairu.sessions.trace_council_wire import (
    WIRE_BALLOTS,
    WIRE_FINDINGS,
    WIRE_GRANT_SCOPE,
    WIRE_PASSAGES,
    make_brief_probe,
    make_wire_probe,
    validate_wire_findings,
    validate_wire_grant_scope,
    validate_wire_passages,
)


def wire_probe(brief, passage_count, *, finding_count=None):
    compare = make_brief_probe(b"fixture-context-key", json.dumps(brief), passage_count, finding_count=finding_count)
    return make_wire_probe(compare, finding_count=finding_count)


def test_private_council_seat_retains_only_lesson_dispositions(tmp_path):
    from llmcore.models import ContextPreparationDetails, ContextPreparationEvidence, Message
    from llmcore.routing.observations import ObservationRequest

    from wairu.sessions.trace import TraceRecorder, inspect_trace
    from wairu.sessions.trace_council_inputs import (
        council_input_basis,
        council_memory_brief_matches,
        inspect_council_inputs,
    )
    from wairu.sessions.trace_council_wire import PREPARED_MEMORY
    from wairu.sessions.trace_export import export_shareable_trace

    def chat(*, attempt_observer, attempt_context):
        raise AssertionError("The observer fixture never sends a provider request")

    lessons = [{"id": f"private-id-{index}", "revision": 3, "text": f"private lesson {index}"} for index in range(4)]
    field = "private_owner_taught_lessons"
    material = {"question": "Proceed?", "options": ["yes", "no"], field: lessons}
    pins = [{key: row[key] for key in ("id", "revision")} for row in lessons]
    assert council_memory_brief_matches(material, pins)
    assert not council_memory_brief_matches(material, [{**pins[0], "revision": 2}, *pins[1:]])
    brief = json.dumps(material)
    path = tmp_path / "council.jsonl"
    recorder = TraceRecorder(path, council_id="a" * 32, provider_attempts=True, trace_context=True,
                             trace_http=True, trace_http_bodies=1, body_workspace=tmp_path)
    try:
        options = recorder.provider_options(
            chat, council_inputs=(council_input_basis(4, False, None, None, []), "Review independently.", brief),
            council_memory_count=4, participant="seat", seat=1, round=1, brief_revision=1, attempt=1,
        )
        policy = options["attempt_context"]
        assert policy.text_probe.query is not None
        assert policy.http_observer is None and policy.http_body_observer is None
        assert policy.prepared_query_observer is not None and not policy.capture_native_input
        altered = [lessons[0], {**lessons[1], "revision": 4}, lessons[3], lessons[3],
                   {"id": "new-unadmitted-id", "revision": 1, "text": "new private text"}]
        context = [Message(role="system", content="Review independently."),
                   Message(role="user", content=json.dumps({**material, field: altered}))]
        details = ContextPreparationDetails(prepared_messages=context)
        evidence = ContextPreparationEvidence(sources=("system", "query"), changes=())
        evidence._message_objects = tuple(details.prepared_messages)
        details.preparation_evidence = evidence
        call = ObservationRequest(options["attempt_observer"], None, policy)
        first = call.begin("provider", "primary", "model", streaming=False)
        first.enter_adapter(details.prepared_messages, None, details)
        first.emit("finished", outcome="failed")
        fallback = call.begin("provider", "secondary", "model", streaming=False)
        fallback.emit("finished", outcome="failed")
    finally:
        recorder.close(0)
    capture = inspect_trace(path, include_context=True)
    report = inspect_council_inputs(capture, "1")
    assert report["adapter_slots"]["query"]["status"] == "changed"
    assert report["private_memory"] == {
        "selected_count": 4, "at_adapter": "partially_confirmed",
        "adapter_lessons": {"state": "observed", "prepared_count": 5, "unadmitted_count": 1, "positions": [5],
                            "lessons": [{"status": "matched", "position": 1}, {"status": "changed", "position": 2},
                                        {"status": "absent"}, {"status": "ambiguous"}]},
    }
    assert inspect_council_inputs(capture, "2")["private_memory"] == {"selected_count": 4, "at_adapter": "unconfirmed"}
    assert "context_manifest" not in capture["provider_attempts"][0]
    assert all(secret not in path.read_text() for secret in ("private lesson", "private-id", "new-unadmitted-id"))
    public = tmp_path / "public.jsonl"
    export_shareable_trace(path, public)
    assert PREPARED_MEMORY not in public.read_text()


def test_private_memory_probe_requires_the_original_brief_and_counts_unselected_lessons():
    from wairu.sessions.trace_council_wire import (
        make_prepared_memory_probe,
        validate_prepared_memory,
    )

    brief = {"question": "Proceed?", "options": ["yes", "no"]}
    compare = make_prepared_memory_probe(b"fixture-context-key", json.dumps(brief), 0)
    assert compare(json.dumps({**brief, "question": "Different decision?"})) == {"state": "unrecognized_brief"}
    assert compare('{"question":"Proceed?","question":"Proceed?","options":[]}') == {"state": "unsupported_brief"}
    assert validate_prepared_memory(compare(json.dumps({**brief, "private_owner_taught_lessons": [{"id": "intruder"}]}))) == {
        "state": "observed", "prepared_count": 1, "unadmitted_count": 1, "positions": [1], "lessons": [],
    }


@pytest.mark.parametrize(("count", "status", "expected"), [
    (0, "matched", "none_selected"),
    (2, "matched", "confirmed"),
    (2, "changed", "unconfirmed"),
    (2, None, "unconfirmed"),
])
def test_private_council_memory_confirmation_requires_a_matching_prepared_query(count, status, expected):
    from wairu.sessions.trace_council_inputs import (
        COUNCIL_MEMORY_INPUT,
        council_input_basis,
        inspect_council_inputs,
    )

    attempt = {
        "provider_attempt": "b" * 32, "participant": "seat", "seat": 1, "round": 1, "brief_revision": 1,
        "attempt": 1, "route_ordinal": 1, "phases": ["adapter_entered"] if status else ["resolved"],
        "council_input_basis": council_input_basis(4, True, None, None, []),
        COUNCIL_MEMORY_INPUT: {"selected_count": count},
    }
    if status:
        attempt["council_input_matches"] = {"system": {"status": "matched", "position": 1},
                                           "query": {"status": status, "position": 2}}
    result = inspect_council_inputs({"provider_attempts": [attempt]}, "1")
    assert result["private_memory"] == {"selected_count": count, "at_adapter": expected}


def test_wire_passages_refuse_ambiguous_slots_and_distinguish_missing_grants():
    passage = {"entry_id": "first", "source": "evidence.md", "text": "original", "start": 0, "end": 8}
    brief = {"question": "Proceed?", "options": ["yes", "no"], "source_passages": [passage]}
    probe = wire_probe(brief, 1)

    def request(query):
        return json.dumps({"messages": [{"role": "user", "content": query}]}).encode()

    assert probe(request(json.dumps({**brief, "question": "Different decision?"}))) == {
        WIRE_PASSAGES: {"state": "unrecognized_brief"},
    }
    assert probe(request('{"question":"Proceed?","question":"Proceed?","options":["yes","no"]}')) == {
        WIRE_PASSAGES: {"state": "unsupported_request"},
    }
    observed = probe(request(json.dumps({**brief, "source_passages": [passage, {**passage, "text": "duplicate"}]})))
    assert observed[WIRE_PASSAGES] == {"state": "observed", "wire_count": 2, "passages": [{"status": "ambiguous"}]}
    assert observed[WIRE_GRANT_SCOPE] == {"wire_count": 2, "unadmitted_count": 0, "positions": []}
    assert probe(request(json.dumps({"question": brief["question"], "options": brief["options"]})))[WIRE_PASSAGES] == {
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
    probe = wire_probe(brief, 3)
    edited = {**brief, "source_passages": [{**passages[1], "text": "modified"}, passages[0]]}
    [first, second] = [json.dumps(value) for value in (brief, edited)]
    block = {"type": block_type, "text": second}
    user = {"role": "user", "content": [block]}

    def observe(request):
        return probe(json.dumps(request).encode(), endpoint=endpoint)[WIRE_PASSAGES]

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


def test_grant_scope_checks_unsampled_grants_and_bounds_wire_positions():
    admitted = [{"entry_id": f"admitted-{i}", "text": "fixture"} for i in range(25)]
    brief = {"question": "Proceed?", "options": ["yes", "no"], "source_passages": admitted}
    probe = wire_probe(brief, 25)
    actual = [admitted[-1], *admitted[:24], *({"entry_id": f"outside-{i}"} for i in range(28))]
    payload = {"messages": [{"role": "user", "content": json.dumps({**brief, "source_passages": actual})}]}
    observed = probe(json.dumps(payload).encode())
    matches, scope = observed[WIRE_PASSAGES], observed[WIRE_GRANT_SCOPE]
    assert matches["passages"] == [{"status": "matched", "position": n} for n in range(2, 26)]
    assert scope == {"wire_count": 53, "unadmitted_count": 28, "positions": list(range(26, 50))}
    assert validate_wire_grant_scope(scope, matches) == scope
    for invalid in ({**scope, "positions": [1, *range(2, 25)]}, {**scope, "unadmitted_count": 31},
                    {**scope, "positions": [26] * 24}, {**scope, "wire_count": 52}):
        with pytest.raises(ValueError, match="HTTP"):
            validate_wire_grant_scope(invalid, matches)
    with pytest.raises(ValueError, match="unmatched wire coverage"):
        validate_wire_grant_scope(scope, None)


def test_grant_scope_checks_briefs_with_no_admitted_passages():
    brief = {"question": "Proceed?", "options": ["yes", "no"], "source_round": 1}
    probe = wire_probe(brief, 0)
    for actual in ([], [{"entry_id": "not-granted"}]):
        payload = {"input": json.dumps({**brief, "source_passages": actual})}
        observed = probe(json.dumps(payload).encode(), endpoint="responses")
        assert WIRE_PASSAGES not in observed
        assert observed[WIRE_GRANT_SCOPE] == {"wire_count": len(actual), "unadmitted_count": len(actual),
                                             "positions": list(range(1, len(actual) + 1))}


def test_consultation_wire_uses_the_admitted_deliverables_and_source_terms():
    contract = {"deliverables": ["Test"], "max_findings": 1, "field_chars": 128}
    passage = {"entry_id": "first", "text": "quoted passage"}
    brief = {"question": "Which check is needed?", "consultation": contract, "source_passages": [passage]}
    probe = wire_probe(brief, 1)

    def observe(material):
        body = {"messages": [{"role": "user", "content": json.dumps(material)}]}
        return probe(json.dumps(body).encode())[WIRE_PASSAGES]

    assert observe(brief) == {"state": "observed", "wire_count": 1, "passages": [{"position": 1, "status": "matched"}]}
    assert observe({**brief, "source_passages": [{**passage, "text": "different passage"}]})["passages"] == [
        {"position": 1, "status": "changed"},
    ]
    assert observe({**brief, "consultation": {**contract, "deliverables": ["Different"]}}) == {"state": "unrecognized_brief"}
    assert observe({**brief, "options": ["Yes", "No"]}) == {"state": "unsupported_request"}


def test_wire_findings_handle_duplicate_identity_and_independent_passage_failures():
    first, second = ({"id": f"finding-{i}", "summary": "private"} for i in (1, 2))
    brief = {"question": "Proceed?", "options": ["yes", "no"], "review_evidence": {"findings": [first, second]}}
    probe = wire_probe(brief, 0, finding_count=2)

    def observe(value):
        return probe(json.dumps({"input": json.dumps(value)}).encode(), endpoint="responses")

    observed = observe({**brief, "source_passages": None, "review_evidence": {
        "findings": [second, {"id": "outside", "summary": "new"}, second],
    }})
    assert observed[WIRE_PASSAGES] == {"state": "unsupported_request"}
    findings = observed[WIRE_FINDINGS]
    assert validate_wire_findings(findings) == {
        "state": "observed", "wire_count": 3, "findings": [{"status": "absent"}, {"status": "ambiguous"}],
        "unadmitted_count": 1, "positions": [2],
    }
    with pytest.raises(ValueError, match="HTTP"):
        validate_wire_findings({**findings, "wire_count": 2})
    assert observe({**brief, "review_evidence": None})[WIRE_FINDINGS] == {"state": "unsupported_request"}
    del brief["review_evidence"]
    assert observe(brief)[WIRE_FINDINGS]["findings"] == [{"status": "absent"}, {"status": "absent"}]


def test_a_parseable_request_prefix_does_not_prove_an_evidence_match(tmp_path):
    from wairu.sessions.trace import TraceRecorder

    context = pytest.importorskip("llmcore.routing.context_manifest")
    if "http_body_observer" not in context.AttemptContextPolicy.__dataclass_fields__:
        pytest.skip("Requires the bounded native HTTP body callback")

    def chat(*, attempt_observer, attempt_context):
        raise AssertionError("The observer fixture never sends a provider request")

    path = tmp_path / "council.jsonl"
    brief = json.dumps({
        "question": "Proceed?", "options": ["yes", "no"],
        "source_round": 1,
        "previous_round": [
            {"seat": "private-ballot-seat", "status": "voted", "ballot": {"rationale": "private ballot text"}},
            {"seat": "second", "status": "withheld", "ballot": None},
        ],
        "source_passages": [{"entry_id": "first", "text": "fixture grant"}],
        "review_evidence": {"findings": [{"id": "finding-secret", "summary": "private finding"}]},
    })
    data = json.dumps({"messages": [{"role": "user", "content": brief}]}).encode()
    recorder = TraceRecorder(path, council_id="a" * 32, provider_attempts=True, trace_context=True, trace_http=True)
    try:
        options = recorder.provider_options(
            chat, council_inputs=({"passage_count": 1, "blind_findings": {"count": 1}, "ballot_count": 2},
                                  "Review independently.", brief),
            participant="facilitator", round=2, brief_revision=1, attempt=1,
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
    scope = ["council_wire_grant_scope" in record for line in saved.splitlines()
             if (record := json.loads(line))["kind"] == "provider.transport"]
    assert scope == [False, True, True, False, False, True]
    findings = [record[WIRE_FINDINGS] for line in saved.splitlines()
                if (record := json.loads(line))["kind"] == "provider.transport"]
    matched = {"state": "observed", "wire_count": 1, "findings": [{"status": "matched", "position": 1}],
               "unadmitted_count": 0, "positions": []}
    assert findings == [
        {"state": "incomplete_body"},
        matched, matched, {"state": "unsupported_request"}, {"state": "unsupported_request"}, matched,
    ]
    ballots = [record[WIRE_BALLOTS] for line in saved.splitlines()
               if (record := json.loads(line))["kind"] == "provider.transport"]
    matched = {"state": "observed", "wire_count": 2, "unadmitted_count": 0, "positions": [],
               "ballots": [{"status": "matched", "position": pos} for pos in (1, 2)]}
    assert ballots == [
        {"state": "incomplete_body"},
        matched, matched, {"state": "unsupported_request"}, {"state": "unsupported_request"}, matched,
    ]
    assert "fixture grant" not in saved
    assert "private finding" not in saved and "finding-secret" not in saved
    assert "private ballot text" not in saved and "private-ballot-seat" not in saved
