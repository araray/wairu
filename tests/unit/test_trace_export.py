"""Check the portable evidence contract and exclusive publication."""

import hashlib
import json
import os

import pytest

from tests.unit.test_trace import write_provider_trace
from tests.unit.test_trace_context import write_context_trace
from wairu.sessions.trace import TraceRecorder, inspect_trace_command
from wairu.sessions.trace_export import SHAREABLE_SCHEMA, export_shareable_trace, read_trace_report


def test_shareable_trace_preserves_route_order_and_loss_without_source(tmp_path):
    source = tmp_path / "private run.jsonl"
    output = tmp_path / "shareable report.jsonl"
    write_provider_trace(source)
    rows = [json.loads(line) for line in source.read_text().splitlines(keepends=True) if line]
    rows[-1:] = []  # Keep the closed host model step and lose the trace footer.
    rows[-1]["seq"] += 1
    rows[0]["unrecognized"] = {"session_path": "/private-sentinel"}
    source.write_text("".join(json.dumps(row) + "\n" for row in rows) + '{"interrupted":"tail-sentinel')
    excluded = (
        "review-seat", "fallback-seat", "deepseek", "kimi", "daily", "/private-sentinel", "tail-sentinel",
        "a" * 32, "b" * 32, "c" * 32, "e" * 64, rows[0]["run"],
    )
    report = export_shareable_trace(source, output)
    source.unlink()
    assert report == read_trace_report(output)
    assert report["schema"] == SHAREABLE_SCHEMA
    assert not report["closed"]
    assert report["capture"] == {
        "missing_file_events": 1, "missing_provider_observations": 1, "provider_unavailable_calls": 0,
    }
    failed, fallback = report["attempts"]
    assert (failed["request"], fallback["request"], failed["route_ordinal"], fallback["route_ordinal"]) == (1, 1, 1, 2)
    assert failed["host"] == fallback["host"] == {"kind": "step", "attempt": 1}
    assert failed["status_code"] == 429 and failed["outcome"] == "failed"
    assert failed["directions"]["response"] == {
        "boundary": "provider_error_status", "representation": "semantic_metadata",
        "completeness": "partial", "payload": "withheld",
    }
    assert not fallback["finished"] and fallback["outcome"] == "unconfirmed"
    assert fallback["directions"]["response"]["completeness"] == "missing"
    assert [event["provider_attempt"] for event in report["events"] if "provider_attempt" in event] == [1, 1, 2]
    assert all(value not in output.read_text() for value in excluded)
    assert output.stat().st_mode & 0o777 == 0o600
    text = inspect_trace_command(f'"{output}"')
    assert "Shareable trace" in text and "HTTP 429" in text and "route 2 · unconfirmed" in text
    assert "1 missing provider observations" in text and "1 missing file events" in text


def test_context_fingerprints_are_omitted_and_rechecksummed_unknown_fields_fail(tmp_path):
    source, output = tmp_path / "private.jsonl", tmp_path / "export.jsonl"
    write_context_trace(source)
    report = export_shareable_trace(source, output)
    header, contents = output.read_bytes().splitlines(keepends=True)
    assert report["attempts"][0]["directions"]["request"]["boundary"] == "normalized_adapter_input"
    assert report["attempts"][0]["directions"]["request"]["completeness"] == "partial"
    assert b"context_manifest" not in contents and b"fingerprint" not in contents
    assert b"read_file" not in contents and b"d" * 32 not in contents
    output.write_bytes(header + contents.replace(b'"closed":true', b'"closed":false'))
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_trace_report(output)
    payload = json.loads(contents)
    payload["attempts"][0]["host"]["workspace"] = "unexpected-private"
    contents = json.dumps(payload).encode() + b"\n"
    manifest = json.loads(header)
    manifest["sha256"] = hashlib.sha256(contents).hexdigest()
    output.write_bytes(json.dumps(manifest, separators=(",", ":")).encode() + b"\n" + contents)
    with pytest.raises(ValueError, match="Invalid shareable trace evidence"):
        read_trace_report(output)


def test_legacy_export_keeps_local_approval_effect_order_and_omits_journal_links(tmp_path):
    path = tmp_path / "turn.jsonl"
    turn_id = "d" * 32
    sink = TraceRecorder(path, turn_id=turn_id)
    try:
        with sink.attempt(1, 0, 0):
            pass
        call = sink.propose("patch_file")
        sink.tool_event("approval.requested", call)
        sink.tool_event("approval.denied", call)
        sink.receipt("effect.reconciled", 374872374)
    finally:
        sink.close(0)
    output = tmp_path / "portable.jsonl"
    report = export_shareable_trace(path, output)
    assert report["source_schema"] == "wairu.trace.v2" and report["closed"]
    assert report["capture"]["missing_provider_observations"] is None
    proposal, request, denial, receipt = report["events"][3:-1]
    assert [item["kind"] for item in (proposal, request, denial, receipt)] == [
        "call.proposed", "approval.requested", "approval.denied", "effect.reconciled",
    ]
    assert [item["call"] for item in (proposal, request, denial)] == [call] * 3
    assert all(value not in output.read_text() for value in (turn_id, "patch_file", "374872374", "journal_seq"))


def test_exclusive_export_leaves_original_and_never_publishes_failed_write(tmp_path, monkeypatch):
    path = tmp_path / "private.jsonl"
    write_provider_trace(path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        export_shareable_trace(path, path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    output = tmp_path / "output.jsonl"
    output.symlink_to(path)
    with pytest.raises(FileExistsError):
        export_shareable_trace(path, output)
    assert output.is_symlink() and path.read_bytes() == original
    output.unlink()

    def no_space(fd):
        raise OSError("fixture write failure")

    monkeypatch.setattr(os, "fsync", no_space)
    with pytest.raises(OSError, match="fixture write failure"):
        export_shareable_trace(path, output)
    assert list(tmp_path.iterdir()) == [path]
