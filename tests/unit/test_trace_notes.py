"""Trace notes remain separate from the source bytes and verify their exact evidence."""

import json
import os
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from typer.testing import CliRunner

from tests.unit.test_trace_context import write_context_trace
from wairu.cli.main import app
from wairu.sessions.journal import SessionJournal
from wairu.sessions.trace import TracePrefix, inspect_trace, inspect_trace_command
from wairu.sessions.trace_export import export_shareable_trace
from wairu.sessions.trace_notes import add_trace_note, inspect_note_checkpoint, list_trace_notes


def write_rows(path, rows):
    path.write_bytes(b"".join((json.dumps(row) + "\n").encode() for row in rows))


def test_checkpoint_keeps_the_observation_before_a_later_reply(tmp_path):
    path = tmp_path / "growing.jsonl"
    write_context_trace(path)
    header, first, second, close = [json.loads(line) for line in path.read_text().splitlines()]
    second.update(provider_request="b" * 32, route_ordinal=1, observation_sequence=1)
    write_rows(path, [header, first, second])
    journal = SessionJournal(tmp_path / "journal")
    location = {"journal": journal, "workspace": tmp_path}
    assert list_trace_notes(path, **location)["notes"] == [] and not journal.path.exists()
    original = path.read_bytes()
    saved = add_trace_note(path, "1", "Earlier messages could explain the discrepancy.", subject="context",
                           hypothesis=True, counterexample="The same result with an empty history.",
                           evidence=("2", "2", "1"), **location)
    assert path.read_bytes() == original
    with path.open("ab") as writer:
        returned = {key: value for key, value in first.items() if key != "context_manifest"}
        returned.update(seq=4, phase="finished", outcome="returned", observed_ns=3, observation_sequence=2)
        for row in [returned, {**close, "seq": 5}]:
            writer.write((json.dumps(row) + "\n").encode())
    [note] = list_trace_notes(path, "1", **location)["notes"]
    assert note["source"] == "operator" and note["author"] and note["subject"] == "context"
    assert note["kind"] == "hypothesis" and note["id"] == saved["id"] and note["evidence_attempts"] == [2]
    assert note["counterexample"] == "The same result with an empty history."
    checkpoint = inspect_note_checkpoint(path, saved["id"], **location)
    assert checkpoint["attempt"]["phases"] == ["adapter_entered"]
    assert checkpoint["attempt"]["outcome"] == "unconfirmed" and checkpoint["attempt"]["finished"] is False
    assert checkpoint["note"]["anchor"]["trace_sequence"] == 2
    assert checkpoint["note"]["evidence_attempts"] == [2] and checkpoint["missing_events"] == 0
    copy = tmp_path / "moved.jsonl"
    copy.write_bytes(path.read_bytes())
    assert list_trace_notes(copy, **location)["notes"] == [note]
    other = tmp_path / "other"
    other.mkdir()
    assert not list_trace_notes(copy, journal=journal, workspace=other)["notes"]
    with path.open("ab") as writer:
        writer.write(b"invalid later capture data\n")
    assert inspect_note_checkpoint(path, saved["id"], **location) == checkpoint


@pytest.mark.parametrize("changed", ["anchor", "citation"])
def test_replaced_prefix_hides_a_note_even_with_same_run_and_attempt_ids(tmp_path, changed):
    path = tmp_path / "original.jsonl"
    write_context_trace(path)
    location = {"journal": SessionJournal(tmp_path / "journal"), "workspace": tmp_path}
    saved = add_trace_note(path, "1", "A private operator claim", evidence=("2",), **location)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1 if changed == "anchor" else 2]["model"] = "other-model"
    write_rows(path, rows)
    notes = list_trace_notes(path, "1", **location)
    assert notes == {"schema": "wairu.trace.notes.v1", "notes": [], "unmatched": 1}
    with pytest.raises(ValueError, match="no longer verifies"):
        inspect_note_checkpoint(path, saved["id"], **location)


def test_concurrent_notes_use_one_scoped_sequence(tmp_path):
    path = tmp_path / "native.jsonl"
    write_context_trace(path)
    journal = SessionJournal(tmp_path / "journal")
    kwargs = {"journal": journal, "workspace": tmp_path}
    add_trace_note(path, "1", "Original", **kwargs)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda n: add_trace_note(path, "1", f"Note {n}", **kwargs), range(12)))
    notes = list_trace_notes(path, "1", **kwargs)["notes"]
    assert sorted(row["sequence"] for row in results) == list(range(2, 14))
    assert len({row["id"] for row in notes}) == 13


def test_note_refuses_a_changed_browser_snapshot(tmp_path):
    path = tmp_path / "native.jsonl"
    write_context_trace(path)
    prefix = TracePrefix()
    inspect_trace(path, prefix=prefix)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]["model"] = "changed-model"
    write_rows(path, rows)
    journal = SessionJournal(tmp_path / "journal")
    with pytest.raises(ValueError, match="changed after this attempt was viewed"):
        add_trace_note(path, "2", "A draft hypothesis", checkpoint=prefix.checkpoint(), journal=journal)
    assert not journal.path.exists()


def test_cli_and_slash_keep_claim_files_out_of_capture_and_export(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "native trace.jsonl"
    write_context_trace(path)
    claim = tmp_path / "claim.txt"
    claim.write_text("Private claim.\nSecond line.\n")
    captured = path.read_bytes()
    runner = CliRunner()
    args = ["trace", "note", str(path), "1", "--claim-file", str(claim), "--subject", "tools", "--evidence", "2"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, (result.stdout, result.exception)
    identifier = json.loads(result.stdout)["id"]
    listed = runner.invoke(app, ["trace", "notes", str(path), "1", "--tree"])
    assert listed.exit_code == 0
    assert listed.stdout.strip() == inspect_trace_command(f"notes {shlex.quote(str(path))} 1")
    assert "Private claim.\nSecond line." in listed.stdout
    checkpoint = runner.invoke(app, ["trace", "checkpoint", str(path), identifier, "--tree"])
    assert checkpoint.exit_code == 0 and "Saved trace checkpoint" in checkpoint.stdout
    assert path.read_bytes() == captured
    exported = tmp_path / "shareable.jsonl"
    export_shareable_trace(path, exported)
    assert "Private claim" not in exported.read_text()
    with pytest.raises(ValueError, match="original native capture"):
        list_trace_notes(exported)
    with pytest.raises(ValueError, match="Give a claim or one"):
        add_trace_note(path, "1", "duplicated", claim_file=claim)
    with pytest.raises(ValueError, match="printable claim"):
        add_trace_note(path, "1", "bad\x1b[31m")


def test_real_avui_terminal_saves_and_lists_private_trace_notes(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    path = tmp_path / "observations.jsonl"
    write_context_trace(path)
    script = """import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

asyncio.run(WairuAvui(ReviewSession()).run())
"""
    env = {**os.environ, "HOME": str(tmp_path), "TERM": "xterm-256color"}
    run_terminal_case([sys.executable, "-B", "-c", script], env, [
        (b"Enter sends", b'/trace note observations.jsonl 1 "A private hypothesis." --hypothesis'),
        (b"Saved hypothesis", b"/trace notes observations.jsonl 1"),
        (b"A private hypothesis.", b"/quit"),
    ], cwd=tmp_path, dimensions=(28, 94))
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    [note] = list_trace_notes(path, journal=journal, workspace=tmp_path)["notes"]
    assert note["claim"] == "A private hypothesis." and note["kind"] == "hypothesis"


def test_real_avui_trace_comparison_keeps_the_viewed_checkpoint(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    path = tmp_path / "comparison.jsonl"
    write_context_trace(path)
    header, first, second, close = [json.loads(line) for line in path.read_text().splitlines()]
    second.update(provider_request="b" * 32, route_ordinal=1, observation_sequence=1)
    write_rows(path, [header, first, second])

    def finish_attempt():
        returned = {key: value for key, value in second.items() if key != "context_manifest"}
        returned.update(seq=4, phase="finished", outcome="returned", observed_ns=3, observation_sequence=2)
        with path.open("ab") as writer:
            for row in (returned, {**close, "seq": 5}):
                writer.write((json.dumps(row) + "\n").encode())
        return b"The second route may have received less context.\r"

    script = """import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

asyncio.run(WairuAvui(ReviewSession()).run())
"""
    env = {**os.environ, "HOME": str(tmp_path), "TERM": "xterm-256color"}
    run_terminal_case([sys.executable, "-B", "-c", script], env, [
        (b"Enter sends", b"/trace browse comparison.jsonl\r"),
        (b"F7 notes", b" \x1b[B\r"),
        (b"After", b"\x1b[18~"),
        ((b"Citing attempt 1", b"New hypothesis"), b"\x1b[B\r"),
        (b"Enter saves privately", finish_attempt),
        (b"Saved trace checkpoint", b"\x1b"),
        (b"Base attempt 1", b"\x1b[18~"),
        (b"New hypothesis", b"\x1b[B\x1b[B\r"),
        (b"Saved trace checkpoint", b"\x1b"),
        (b"Base attempt 1", b"\x1b"),
        (b"Enter sends", b"/quit\r"),
    ], cwd=tmp_path, dimensions=(28, 110), line_input=False)
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    location = {"journal": journal, "workspace": tmp_path}
    [note] = list_trace_notes(path, "2", **location)["notes"]
    assert note["kind"] == "hypothesis" and note["evidence_attempts"] == [1]
    assert note["claim"] == "The second route may have received less context."
    assert note["anchor"]["trace_sequence"] == 3
    checkpoint = inspect_note_checkpoint(path, note["id"], **location)
    assert checkpoint["attempt"]["outcome"] == "unconfirmed" and checkpoint["attempt"]["finished"] is False
