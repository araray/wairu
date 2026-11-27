"""Local context comparisons expose differences without message contents."""

from wairu.repl.context_view import format_alternate_context


def _candidate(instance, messages, sources):
    return {
        "offer": {"instance": instance, "model": "team/chat"},
        "context": {
            "prepared_messages": messages,
            "preparation_evidence": {"sources": sources},
            "available_context_tokens": 4000,
            "final_token_count": 1000,
            "max_context_length": 8192,
        },
    }


def _message(identity, role, content, **fields):
    return {"id": str(identity), "role": role, "content": content, **fields}


def test_context_comparison_reports_the_removed_history_and_native_exchange():
    system = _message(1, "system", "Private workspace guidance")
    request = _message(3, "assistant", "", tool_calls=[{
        "id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"},
    }])
    result = _message(4, "tool", "Private file evidence", tool_call_id="call-1")
    reference = _candidate("large", [system, _message(2, "user", "Private older request"), request, result,
                                     _message(5, "user", "Private draft")],
                           ["system", "history", "tool_exchange", "tool_exchange", "query"])
    smaller = _candidate("small", [system, _message(6, "user", "Private draft")], ["system", "query"])
    unavailable = {"offer": {"instance": "offline", "model": "team/chat"}, "unavailable": "Missing key"}
    report = format_alternate_context([unavailable, reference, smaller], tools=[], omissions=[])
    assert report.index("Missing key") < report.index("Prepared message reference")
    assert "Prepared messages vs reference · 5 → 2 · 2 matching" in report
    assert "Removed · 1 history user · reference #2" in report
    assert "Removed · 1 tool exchange assistant" in report and "Removed · 1 tool exchange tool" in report
    assert "Private" not in report and "call-1" not in report


def test_context_comparison_identifies_unobserved_middle_messages():
    messages = [_message(index, "user", f"Private history {index}") for index in range(40)]
    reference = _candidate("large", messages, ["history"] * 40)
    smaller = _candidate("small", messages[:20] + messages[21:], ["history"] * 39)
    report = format_alternate_context([reference, smaller], tools=[], omissions=[])
    assert "Prepared messages vs reference · 40 → 39 · 32 matching" in report
    assert "8 reference / 7 candidate messages unverified" in report
    assert "Removed" not in report and "Private history" not in report
