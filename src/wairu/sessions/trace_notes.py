"""Store operator analysis alongside byte-verified native trace checkpoints."""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from getpass import getuser
from pathlib import Path
from uuid import uuid4

from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal
from wairu.sessions.trace import _RECORD_LIMIT, TracePrefix, TraceProjection
from wairu.sessions.trace_context import _select_attempt
from wairu.sessions.trace_export import _PREFIXES
from wairu.sessions.trace_follow import open_capture

_CATEGORY = "trace-note"
_NOTE_KIND = "trace.note_added"
_NOTE_ID = re.compile(r"[a-f0-9]{32}")
_EVIDENCE_LIMIT = 8


@dataclass
class _Capture:
    report: dict
    by_sequence: dict[int, dict]
    by_attempt: dict[str, dict]
    checkpoint: tuple[int, str]

    def select(self, selector):
        return _select_attempt(self.report["provider_attempts"], selector)[1]["provider_attempt"]

    def verify(self, pin):
        sequence = pin.get("trace_sequence") if isinstance(pin, dict) else None
        return type(sequence) is int and self.by_sequence.get(sequence) == pin


def _read_capture(stream, extent):
    if stream.peek(max(map(len, _PREFIXES))).startswith(_PREFIXES):
        raise ValueError("Trace notes require the original native capture")
    projection = TraceProjection()
    prefix = TracePrefix()
    by_sequence, by_attempt = {}, {}
    while stream.tell() < extent:
        line = stream.readline(min(_RECORD_LIMIT + 1, extent - stream.tell()))
        if not line or (row := projection.accept_line(line)) is None:
            break
        prefix.add(line)
        if row["kind"] == "provider.observation":
            through, digest = prefix.checkpoint()
            pin = {
                "attempt_id": row["provider_attempt"], "trace_sequence": row["seq"],
                "phase": row["phase"], "through_bytes": through, "sha256": digest,
            }
            by_sequence[row["seq"]] = by_attempt[row["provider_attempt"]] = pin
    report = projection.snapshot()
    if "provider_attempts" not in report:
        raise ValueError("Trace notes require a native capture with provider observations")
    return _Capture(report, by_sequence, by_attempt, prefix.checkpoint())


def _scope(workspace, run):
    return str(Path(workspace or Path.cwd()).resolve()), run


def _note_stream(workspace, run):
    return "trace-notes:" + contract_digest({"workspace": workspace, "run": run})


def _text(value, field, limit, *, multiline=False):
    value = value.strip()
    if (not value or any(not (char.isprintable() or (multiline and char == "\n")) for char in value)
            or len(value.encode("utf-8")) > limit):
        raise ValueError(f"Enter a printable {field} of up to {limit} UTF-8 bytes")
    return value


def _local_author():
    try:
        from pwd import getpwuid

        return getpwuid(os.geteuid()).pw_name
    except (ImportError, KeyError):
        return getuser()


def add_trace_note(
    path, selector, claim=None, *, claim_file=None, subject=None, hypothesis=False, counterexample=None, evidence=(),
    journal=None, workspace=None, checkpoint=None,
):
    if (claim is None) == (claim_file is None):
        raise ValueError("Give a claim or one --claim-file")
    if claim_file is not None:
        with open_capture(Path(claim_file).expanduser()) as (stream, _):
            data = stream.read(2049)
        if len(data) > 2048:
            raise ValueError("The claim file exceeds 2048 UTF-8 bytes")
        claim = data.decode("utf-8")
    claim = _text(claim, "claim", 2048, multiline=True)
    subject = _text("general" if subject is None else subject, "subject", 120)
    if counterexample is not None:
        counterexample = _text(counterexample, "counterexample", 2048, multiline=True)
    if len(evidence) > _EVIDENCE_LIMIT:
        raise ValueError(f"Cite up to {_EVIDENCE_LIMIT} additional attempts")
    with open_capture(Path(path).expanduser()) as (stream, info):
        extent = info.st_size if checkpoint is None else checkpoint[0]
        if extent > info.st_size:
            raise ValueError("The capture changed after this attempt was viewed. Reopen the trace before saving.")
        capture = _read_capture(stream, extent)
        if checkpoint is not None and capture.checkpoint != checkpoint:
            raise ValueError("The capture changed after this attempt was viewed. Reopen the trace before saving.")
    attempt = capture.select(selector)
    cited = tuple(dict.fromkeys(capture.select(ref) for ref in evidence))
    note = {
        "version": 1, "id": uuid4().hex, "kind": "hypothesis" if hypothesis else "observation",
        "source": "operator", "author": _text(_local_author(), "local author", 120), "subject": subject,
        "claim": claim, "counterexample": counterexample, "anchor": capture.by_attempt[attempt],
        "evidence": [capture.by_attempt[ref] for ref in cited if ref != attempt],
    }
    journal = journal or default_journal()
    workspace, run = _scope(workspace, capture.report["run"])
    stream_id = _note_stream(workspace, run)
    with journal.transaction(write=True) as db:
        row = db.execute("SELECT tail FROM streams WHERE id=?", (stream_id,)).fetchone()
        sequence = journal.append_in_transaction(
            db, stream=stream_id, workspace=workspace, parent=run, category=_CATEGORY,
            expected_tail=row["tail"] if row else 0, command=note["id"], kind=_NOTE_KIND, body=note,
        )
    return {"id": note["id"], "sequence": sequence, "kind": note["kind"], "trace_sequence": note["anchor"]["trace_sequence"]}


def _stored_notes(journal, workspace, run):
    stream = _note_stream(workspace, run)
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND parent=? AND category=?",
                          (stream, workspace, run, _CATEGORY)).fetchone() is None:
                return []
            return [event for event in journal.replay_in(db, workspace, _CATEGORY, stream)
                    if event["kind"] == _NOTE_KIND and event["body"].get("version") == 1]
    except (FileNotFoundError, UninitializedJournal):
        return []


def _verified_note(capture, event):
    note = event["body"]
    if capture.verify(note["anchor"]) and all(capture.verify(pin) for pin in note["evidence"]):
        return {**note, "saved_at": event["at"], "sequence": event["seq"]}
    return None


def list_trace_notes(path, selector=None, *, journal=None, workspace=None):
    with open_capture(Path(path).expanduser()) as (stream, info):
        capture = _read_capture(stream, info.st_size)
    selected = capture.select(selector) if selector is not None else None
    workspace, run = _scope(workspace, capture.report["run"])
    numbers = {item["provider_attempt"]: number for number, item in enumerate(capture.report["provider_attempts"], 1)}
    notes, unmatched = [], 0
    for event in _stored_notes(journal or default_journal(), workspace, run):
        attempt = event["body"]["anchor"]["attempt_id"]
        if selected is not None and attempt != selected:
            continue
        if note := _verified_note(capture, event):
            notes.append({**note, "attempt_number": numbers[attempt], "evidence_attempts": [
                numbers[pin["attempt_id"]] for pin in note["evidence"]
            ]})
        else:
            unmatched += 1
    return {"schema": "wairu.trace.notes.v1", "notes": notes, "unmatched": unmatched}


def inspect_note_checkpoint(path, note_id, *, journal=None, workspace=None):
    if not _NOTE_ID.fullmatch(note_id):
        raise ValueError("Choose a note ID from trace notes")
    with open_capture(Path(path).expanduser()) as (stream, info):
        header_bytes = len(stream.readline(min(_RECORD_LIMIT + 1, info.st_size)))
        stream.seek(0)
        header = _read_capture(stream, header_bytes)
        workspace, run = _scope(workspace, header.report["run"])
        event = next((row for row in _stored_notes(journal or default_journal(), workspace, run)
                      if row["body"]["id"] == note_id), None)
        if event is None:
            raise ValueError("No matching note for this capture in this workspace")
        anchor = event["body"]["anchor"]
        extent = max(pin["through_bytes"] for pin in (anchor, *event["body"]["evidence"]))
        if extent > info.st_size:
            raise ValueError("This capture no longer verifies the note's evidence")
        stream.seek(0)
        capture = _read_capture(stream, extent)
        if (note := _verified_note(capture, event)) is None:
            raise ValueError("This capture no longer verifies the note's evidence")
        snapshot = capture
        if anchor["through_bytes"] < extent:
            stream.seek(0)
            snapshot = _read_capture(stream, anchor["through_bytes"])
            if not snapshot.verify(anchor):
                raise ValueError("The trace changed during checkpoint inspection")
    number, attempt = _select_attempt(snapshot.report["provider_attempts"], anchor["attempt_id"])
    numbers = {item["provider_attempt"]: i for i, item in enumerate(capture.report["provider_attempts"], 1)}
    note = {**note, "evidence_attempts": [numbers[pin["attempt_id"]] for pin in note["evidence"]]}
    return {
        "schema": "wairu.trace.note-checkpoint.v1", "note": note, "attempt_number": number,
        "attempt": attempt, "missing_events": snapshot.report["missing_events"],
    }


def _describe_note(note, attempt):
    heading = f"{note['kind'].capitalize()} · {note['subject']} · attempt {attempt}"
    lines = [heading, f"Operator {note['author']} · note {note['id']}", note["claim"]]
    if counterexample := note["counterexample"]:
        lines.extend(["Counterexample", counterexample])
    lines.append(f"Trace record {note['anchor']['trace_sequence']} · {note['anchor']['phase'].replace('_', ' ')}")
    if evidence := note.get("evidence_attempts"):
        lines.append("Additional evidence · attempts " + ", ".join(map(str, evidence)))
    return "\n".join(lines)


def format_trace_notes(report):
    lines = ["Private trace notes"]
    if not report["notes"]:
        lines.append("No verified notes in this workspace")
    if report["unmatched"]:
        lines.append(f"Notes with unverifiable evidence · {report['unmatched']}")
    lines.extend(_describe_note(note, note["attempt_number"]) for note in report["notes"])
    return "\n\n".join(lines)


def format_note_checkpoint(report):
    item = report["attempt"]
    instance = item["configured_instance"] or item["provider"] or "unknown provider"
    route = f"{instance}:{item['model']}" if item["model"] else instance
    lines = ["Saved trace checkpoint", _describe_note(report["note"], report["attempt_number"]),
             f"{route} · {item['outcome']} · {report['missing_events']} missing trace records",
             "Observed phases · " + ", ".join(phase.replace("_", " ") for phase in item["phases"])]
    if context := item.get("context"):
        lines.append(f"Prepared input · {context['messages']['observed']} messages · "
                     f"{context['tools']['observed']} tool declarations")
    return "\n\n".join(lines)


def trace_note_command(parts):
    action, *args = parts
    if action == "notes" and len(args) in (1, 2):
        return format_trace_notes(list_trace_notes(*args))
    if action == "checkpoint" and len(args) == 2:
        return format_note_checkpoint(inspect_note_checkpoint(*args))
    if action != "note" or len(args) < 3:
        raise ValueError("Use /trace note FILE ATTEMPT CLAIM, /trace notes FILE [ATTEMPT], or /trace checkpoint FILE NOTE")
    path, attempt, *options = args
    parser = argparse.ArgumentParser(prog="/trace note", add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("claim", nargs="?")
    parser.add_argument("--claim-file")
    parser.add_argument("--subject")
    parser.add_argument("--hypothesis", action="store_true")
    parser.add_argument("--counterexample")
    parser.add_argument("--evidence", action="append", default=[])
    try:
        fields, unknown = parser.parse_known_args(options)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    if unknown:
        raise ValueError("Use /help trace for note options")
    note = add_trace_note(path, attempt, **vars(fields))
    return f"Saved {note['kind']} · note {note['id']} · trace record {note['trace_sequence']}"
