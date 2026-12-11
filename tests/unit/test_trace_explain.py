"""Follow tool calls by proposal position and scoped receipts."""

import json
import shlex

import pytest
from typer.testing import CliRunner

from wairu.cli.main import app
from wairu.sessions.journal import SessionJournal
from wairu.sessions.trace import TraceRecorder, format_trace, inspect_trace, inspect_trace_command
from wairu.sessions.trace_explain import explain_trace_call
from wairu.sessions.trace_export import export_shareable_trace


def fixture_call(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    turn = "a" * 32
    scope = {"journal": journal, "workspace": str(tmp_path)}
    tail = 0

    def append(kind, **body):
        nonlocal tail
        tail = journal.append(stream=turn, workspace=str(tmp_path), category="coding", parent="review",
                              expected_tail=tail, command=str(tail + 1), kind=kind, body=body)
        return tail

    append("turn.opened", version=2)
    proposal = append("attempt.settled", step=0, calls=[
        {"id": "reused-private-wire-id", "name": "patch_file", "arguments": {"path": "private.py"}},
        {"id": "other-private-wire-id", "name": "run_command", "arguments": {"command": "private invocation"}},
    ])
    return turn, scope, append, proposal


def test_pending_call_gains_only_its_own_journal_results(tmp_path):
    turn, scope, append, proposal = fixture_call(tmp_path)
    first = append("approval.requested", step=0, call_id="reused-private-wire-id")
    path = tmp_path / "native.jsonl"
    recorder = TraceRecorder(path, turn_id=turn)
    with recorder.attempt(2, 0, 0):
        call = recorder.propose("patch_file", step=0, proposal_sequence=proposal, invocation=1, catalog="advertised")
        recorder.tool_event("approval.requested", call)
    recorder.close(0)
    explanation = explain_trace_call(path, "1", **scope)
    assert explanation["catalog"] == "advertised"
    chain = explanation["journal"]
    assert chain["disposition"] == "approval_pending" and chain["state"] == "verified"
    assert [row["sequence"] for row in chain["events"]] == [first]
    assert chain["proposal"] == {"step": 0, "proposal_sequence": proposal, "invocation": 1,
                                 "tool": "patch_file", "adopted": False}
    append("approval.decided", step=0, call_id="reused-private-wire-id", approved=False)
    append("tool.result", step=0, executed=False, pending=None,
           result={"call_id": "reused-private-wire-id", "tool_name": "patch_file", "success": False})
    append("attempt.settled", step=1, calls=[{"id": "reused-private-wire-id", "name": "run_command"}])
    append("effect.started", step=1, call_id="reused-private-wire-id")
    append("tool.result", step=1, executed=True, pending=None,
           result={"call_id": "reused-private-wire-id", "tool_name": "run_command", "success": True})
    explanation = explain_trace_call(path, "1", **scope)
    assert explanation["journal"]["disposition"] == "denied"
    assert all(event["step"] == 0 for event in explanation["journal"]["events"])
    assert "private.py" not in json.dumps(explanation) and "reused-private-wire-id" not in json.dumps(explanation)
    (tmp_path / "outside").mkdir()
    assert explain_trace_call(path, "1", journal=scope["journal"], workspace=tmp_path / "outside")["journal"] == {
        "state": "unavailable",
    }


@pytest.mark.parametrize("mismatch", [False, True])
def test_legacy_effect_link_verifies_the_proposal_and_exit_code(tmp_path, mismatch):
    turn, scope, append, proposal = fixture_call(tmp_path)
    effect = append("effect.started", step=0, call_id="other-private-wire-id")
    end = append("tool.result", step=0, executed=True, pending=None,
                 result={"call_id": "other-private-wire-id", "tool_name": "run_command", "success": True,
                         "result": {"returncode": 7, "stdout": "private stdout"}})
    path = tmp_path / "legacy.jsonl"
    recorder = TraceRecorder(path, turn_id=turn)
    with recorder.attempt(2, 0, 0):
        call = (recorder.propose("run_command", step=0, proposal_sequence=proposal, invocation=1)
                if mismatch else recorder.propose("run_command"))
        recorder.tool_event("effect.failed", call, journal_seq=end, step=0, tool="run_command",
                            proposal_sequence=proposal, effect_sequence=effect)
    recorder.close(0)
    report = explain_trace_call(path, "1", **scope)
    if mismatch:
        assert report["journal"] == {"state": "evidence_mismatch"}
    else:
        assert report["journal"]["proposal"]["invocation"] == 2
        assert report["journal"]["disposition"] == "failed"
        assert report["journal"]["events"][-1]["exit_code"] == 7
        assert "private stdout" not in json.dumps(report)


def test_unrecorded_and_shareable_calls_use_only_their_observations(tmp_path):
    native = tmp_path / "unrecorded tool.jsonl"
    recorder = TraceRecorder(native, provider_attempts=True)
    with recorder.attempt(0, 0, 0):
        call = recorder.propose("mcp_private_name", catalog="not_resolved")
        recorder.tool_event("call.unknown", call)
    recorder.close(0)
    native_report = explain_trace_call(native, "1")
    assert native_report["catalog"] == "not_resolved" and native_report["journal"]["state"] == "unrecorded"
    portable = tmp_path / "portable.jsonl"
    export_shareable_trace(native, portable)
    report = explain_trace_call(portable, "1")
    assert report["catalog"] == report["journal"]["state"] == "redacted"
    assert report["observations"] == native_report["observations"]
    assert "mcp_private_name" not in native.read_text()
    command = ["trace", "explain", str(native), "1", "--tree"]
    response = CliRunner().invoke(app, command)
    assert response.exit_code == 0, (response.stdout, response.exception)
    assert response.stdout.strip() == inspect_trace_command(f"explain {shlex.quote(str(native))} 1")
    assert "Tool lookup failed" in response.stdout


def test_private_tool_timings_require_paired_boundaries_from_the_same_capture(tmp_path):
    native = tmp_path / "timed.jsonl"
    base = {"schema": "wairu.trace.v1", "run": "a" * 32}
    events = [
        (1, "run.started", {}),
        (2, "call.proposed", {"call": 1, "tool": "run_command"}),
        (3, "approval.requested", {"call": 1, "elapsed_ns": 10_000_000}),
        (4, "call.proposed", {"call": 2, "tool": "read_file_lines"}),
        (5, "approval.granted", {"call": 1, "elapsed_ns": 250_000_000}),
        (6, "effect.started", {"call": 1, "elapsed_ns": 300_000_000}),
        (7, "effect.started", {"call": 2, "elapsed_ns": 310_000_000}),
        (8, "effect.failed", {"call": 1, "elapsed_ns": 358_000_000}),
        (10, "effect.succeeded", {"call": 2, "elapsed_ns": 400_000_000}),
        (11, "call.proposed", {"call": 3, "tool": "patch_file"}),
        (12, "approval.requested", {"call": 3, "elapsed_ns": 410_000_000}),
        (13, "run.closed", {"dropped": 1, "exit_code": 0}),
    ]
    native.write_text("".join(json.dumps({**base, "seq": seq, "kind": kind, **fields}) + "\n"
                              for seq, kind, fields in events))
    summary = inspect_trace(native)
    first, gapped, pending = summary["tool_calls"]
    assert first["invocation_ns"] == 58_000_000 and first["approval_wait_ns"] == 240_000_000
    assert gapped["last_observation"] == "effect.succeeded" and gapped["invocation_ns"] is None
    assert pending["last_observation"] == "approval.requested" and pending["approval_wait_ns"] is None
    explanation = explain_trace_call(native, "1")
    assert explanation["timings"] == {"approval_wait_ns": 240_000_000, "invocation_ns": 58_000_000}
    assert "Approval wait · 240.0 ms" in format_trace(summary)
    assert "Invocation window · 58.0 ms" in inspect_trace_command(f"explain {shlex.quote(str(native))} 1")
    portable = tmp_path / "shared.jsonl"
    exported = export_shareable_trace(native, portable)
    assert "tool_calls" not in exported and "elapsed_ns" not in portable.read_text()
    assert "timings" not in explain_trace_call(portable, "1")
