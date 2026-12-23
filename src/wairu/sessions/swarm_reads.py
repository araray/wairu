"""Private host receipts for built-in file reads made by one native swarm worker."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from wairu.plugins.text_edits import file_revision
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.journal import contract_bytes, contract_digest
from wairu.sessions.swarm_inbox import WorkerInbox, _scope
from wairu.sessions.swarm_source import REVIEW_FILE_READER, reviewed_commits, valid_committed_source

if TYPE_CHECKING:
    from wairu.sessions.swarm_streams import RecordedWorker
    from wairu.sessions.swarm_view import WorkerResultRef


_PAIR_BOUNDARY = "completed_adapter_tool_pair"
MAX_ARCHIVED_READ_BYTES = 64 * 1024
WORKER_READ_SCHEMA = "wairu.swarm.read-evidence.v1"
WORKER_READ_PAGE = "wairu.swarm.read-page.v1"
READ_PAGE_SIZE = 12


def _page_span(page, *, required):
    rows = page["lines"]
    first, column = page["offset"], page.get("column_offset", 0)
    last = first + len(rows) - 1
    span = {
        "first": first, "last": last, "first_column": column,
        "end_column": len(rows[-1].partition("|")[2]) + (column if first == last else 0),
        "rows_sha256": contract_digest({"lines": rows}),
    }
    if required:
        next_read = page.get("next_read") or {}
        span["end_position"] = (
            [last, next_read["column_offset"]] if next_read.get("offset") == last else [last + 1, 0]
        )
    return span


def _read_page_receipt(inbox, page, feedback, *, committed, checkout=None):
    rows = page.get("lines") if isinstance(page, dict) and "error" not in page else None
    if not rows or not page.get("revision") or not page.get("path"):
        return None
    if committed:
        from llmcore.agents.sandbox.managed_workspace import workspace_path

        source = workspace_path(page["path"])
    else:
        try:
            source = Path(page["path"]).relative_to(checkout.root if checkout else inbox.workspace).as_posix()
        except ValueError:
            return None
    body = {
        **feedback, "source": source, "revision": page["revision"],
        **_page_span(page, required=bool(getattr(inbox, "required_reads", ()))),
    }
    if committed:
        body["committed_source"] = {key: page[key] for key in ("side", "commit", "blob")}
    elif checkout is not None:
        body.update(source_root=str(checkout.root), source_checkout=checkout.binding["assignment"])
    bound = getattr(inbox, "workflow_review_file", None) or {}
    if "workflow_git" in page or "git" in bound:
        expected = {key: bound["git"][key] for key in ("head", "blob")} if "git" in bound else None
        if (expected is None or page.get("workflow_git") != expected
                or page["path"] != bound["path"] or page["revision"] != bound["revision"]):
            raise ValueError("The numbered read differs from its approved workflow Git source")
        body["workflow_git"] = expected
    return {**body, "id": contract_digest(body)}


def prepare_reads(inbox: WorkerInbox | RecordedWorker, session: str, request: str, results, messages,
                  *, guarded=False, reader_tools=None, checkout=None) -> dict:
    """Bind each readable page to the exact native message that carried it."""
    pending, archived, committed_feedback = {}, {}, []
    for result, message in zip(results, messages, strict=True):
        payload, name = result.get("result"), result["tool_name"]
        if not result["success"] or not isinstance(payload, dict):
            continue
        committed = guarded and name == REVIEW_FILE_READER
        if reader_tools is not None and ("read_file_lines" if committed else name) not in reader_tools:
            continue
        if committed or name == "read_file_lines":
            pages = ((None, payload),)
        elif name == "read_file_ranges" and result.get("classify_source_ranges") is True:
            pages = enumerate(payload["results"])
        else:
            continue
        content = message.content.encode()
        feedback = {
            "schema": "wairu.swarm.line-read.v1", "workspace": inbox.workspace, "batch": inbox.batch,
            "generation": inbox.generation, "member": inbox.member, "session": session, "request": request,
            "call": result["call_id"], "feedback": message.id, "feedback_sha256": hashlib.sha256(content).hexdigest(),
        }
        records = []
        for index, page in pages:
            position = {} if index is None else {"range_index": index}
            if record := _read_page_receipt(inbox, page, {**feedback, **position}, committed=committed,
                                            checkout=checkout):
                records.append(record)
        if records:
            pending[message.id] = records
            if committed:
                committed_feedback.append(message.id)
            if len(content) <= MAX_ARCHIVED_READ_BYTES:
                archived[message.id] = content
    if not pending:
        return pending
    with inbox.journal.write_receipts() as db:
        admission = _scope(db, inbox.workspace, inbox.parent, inbox.batch, require_steering=not guarded)
        if (
            admission["generation"] != inbox.generation
            or not db.execute(
                "SELECT 1 FROM events WHERE stream=? AND command=? AND kind='member.started'",
                (inbox.batch, f"{inbox.generation}:start-{inbox.member}"),
            ).fetchone()
        ):
            raise ValueError("Read receipt does not belong to an admitted worker generation")
        if committed_feedback:
            [opening] = db.execute("SELECT body FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'",
                                   (inbox.batch,)).fetchone()
            opening = json.loads(opening)
            commits = reviewed_commits(opening)
            for feedback in committed_feedback:
                if "review_source_receipts" not in opening:
                    pending.pop(feedback)
                    archived.pop(feedback, None)
                elif not valid_committed_source(pending[feedback][0]["committed_source"], commits):
                    raise ValueError("The worker read differs from the admitted Git source")
            if not pending:
                return {}
        db.execute("""CREATE TABLE IF NOT EXISTS swarm_file_reads (
            seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, batch TEXT NOT NULL REFERENCES streams(id),
            member INTEGER NOT NULL, generation INTEGER NOT NULL, body TEXT NOT NULL, confirmation TEXT
        )""")
        db.execute(
            "CREATE INDEX IF NOT EXISTS swarm_file_reads_by_batch ON swarm_file_reads(batch,seq)"
        )
        db.execute("CREATE INDEX IF NOT EXISTS swarm_file_reads_by_member ON swarm_file_reads(batch,member,seq)")
        db.execute("""CREATE TABLE IF NOT EXISTS swarm_read_feedback (
            id TEXT PRIMARY KEY REFERENCES swarm_file_reads(id), content BLOB NOT NULL
        )""")
        for feedback, records in pending.items():
            if guarded:
                previous = [json.loads(row["body"]) for row in db.execute(
                    """SELECT body FROM swarm_file_reads WHERE batch=? AND member=?
                    AND json_extract(body,'$.feedback')=? AND json_type(body,'$.projection_of') IS NULL ORDER BY seq""",
                    (inbox.batch, inbox.member, feedback),
                )]
                if previous:
                    if len(previous) != len(records) or any(
                        {**record, "id": original["id"], "generation": original["generation"]} != original
                        for record, original in zip(records, previous, strict=True)
                    ):
                        raise ValueError("The replayed worker read differs from its original receipt")
                    pending[feedback] = records = previous
            for record in records:
                db.execute(
                    "INSERT INTO swarm_file_reads(id,batch,member,generation,body) VALUES(?,?,?,?,?) ON CONFLICT(id) DO NOTHING",
                    (record["id"], inbox.batch, inbox.member, record["generation"], json.dumps(record)),
                )
                if feedback in archived:
                    db.execute("INSERT INTO swarm_read_feedback VALUES(?,?) ON CONFLICT(id) DO NOTHING",
                               (record["id"], archived[feedback]))
    return pending


def _matching_reads(pending, observations):
    """A completed adapter context must contain the exact message ID, wire ID and result bytes."""
    return [
        record
        for observed in observations
        for record in pending.get(observed.message_id, ())
        if record["request"] == getattr(observed, "request_id", None)
        and (record["call"], record["feedback_sha256"])
        == (observed.call_id, observed.content_sha256)
    ]


def confirm_reads(inbox, pending, observations, response_id, service):
    matched = _matching_reads(pending, observations)
    if (
        not matched
        or not response_id
        or not service
        or not all(service.get(k) for k in ("provider", "model"))
    ):
        return
    with inbox.journal.transaction(write=True) as db:
        admission = _scope(db, inbox.workspace, inbox.parent, inbox.batch)
        if admission["generation"] != inbox.generation:
            return
        _commit_confirmed_reads(db, inbox, matched, response_id, service)


def verify_buffered_feedback(worker, calls, results):
    """Check current sources only when replaying already recorded native feedback."""
    [manifest] = worker.journal.events(worker.workspace, "swarm", worker.batch, limit=1)
    roots = manifest["body"]["policy"]["readers"]
    verified = {}
    for call, result in zip(calls, results, strict=True):
        page = result.get("result")
        if not result["success"] or (isinstance(page, dict) and page.get("error")):
            continue
        if call["name"] != "read_file_lines" or not isinstance(page, dict) or not page.get("revision"):
            raise UnsettledTurn("worker_read_unverifiable", f"Restart the worker to refresh {call['name']} evidence")
        path = call["arguments"]["path"]
        try:
            resolved = resolve_workspace_path(path, roots[call["name"]])
            if str(resolved) == page["path"] and resolved.is_file():
                if resolved not in verified:
                    verified[resolved] = file_revision(resolved)
                if verified[resolved] == page["revision"]:
                    continue
        except (OSError, ValueError, RuntimeError):
            pass
        raise UnsettledTurn("worker_source_changed", f"Restart the worker to refresh {path!r}")


def verify_resumed_worktree_feedback(turn, step, calls, results, *, read_revisions=None):
    """Recheck a partial patch's observation before sending the saved feedback."""
    from wairu.sessions.batch_patch import PATCH_FILES, PATCH_OBSERVED
    from wairu.sessions.patch_undo import PatchUndo

    checkout = turn.worker.checkout
    if len(calls) == 1 and calls[0]["name"] == PATCH_FILES:
        [result] = results
        key = turn.call_key(step, calls[0]["id"])
        proof = (turn.effects.get(key, {}).get("proof") or {}).get("patch_files")
        if (proof and proof.get("publication") == 1 and result.get("recovery") == PATCH_OBSERVED
                and result["result"]["status"] == "stopped"):
            def inspect_path(path, *, write):
                return checkout.resolve(path, [], write=write, inspect_entry=True)

            try:
                observed = PatchUndo(turn.journal, checkout.root).observe(proof, inspect_path, cleanup_stages=False)
            except (OSError, ValueError, sqlite3.Error) as exc:
                raise UnsettledTurn("outcome_unknown", "Could not recheck the saved patch publication") from exc
            if observed != result["result"]["files"]:
                raise UnsettledTurn("worker_source_changed", "Recorded patch file states changed before feedback")
            return
    verify_worktree_feedback(checkout, calls, results, read_revisions=read_revisions)


def verify_worktree_feedback(checkout, calls, results, *, ordered=False, strict_read_revisions=False,
                             read_revisions=None):
    """Validate the last recorded file image per path before resending a round."""
    from wairu.plugins.builtin.files import READ_FILE_RANGES
    from wairu.plugins.patch_files import PATCH_FILES, inspect_patch_files
    from wairu.sessions.swarm_index import INDEX_READER
    from wairu.sessions.swarm_worktrees import (
        WORKTREE_EDITS,
        WORKTREE_NUMBERED_READS,
        WORKTREE_SEARCHES,
        WORKTREE_TOOLS,
    )

    def inspect_path(path, *, write):
        return checkout.resolve(path, [], write=write, inspect_entry=True)

    names = {call["name"] for call in calls}
    numbered_edit_round = bool(names & WORKTREE_EDITS) and names <= WORKTREE_EDITS | WORKTREE_NUMBERED_READS
    latest, latest_patches = {}, {}

    def remember_numbered_read(path, revision):
        if numbered_edit_round or strict_read_revisions:
            previous = latest.get(path)
            if patch := latest_patches.get(path):
                previous = patch[patch["state"]]
            if previous is not None and previous != revision:
                raise UnsettledTurn("worker_source_changed", f"Recorded worktree revisions disagree for {path.name}")
        latest[path] = revision

    for call, result in zip(calls, results, strict=True):
        name, page = call["name"], result.get("result")
        projected = (read_revisions or {}).get(call["id"], {})
        if name == PATCH_FILES and result["success"]:
            try:
                rows = page["files"]
                if not ordered:
                    manifest = [{key: value for key, value in row.items() if key != "state"} for row in rows]
                    if inspect_patch_files(manifest, None, inspect_path) != rows:
                        raise UnsettledTurn("worker_source_changed", "Recorded patch file states changed before feedback")
                for row in rows:
                    path = inspect_path(row["path"], write=True)
                    latest.pop(path, None)
                    if ordered:
                        latest_patches[path] = row
            except (KeyError, OSError, TypeError, ValueError) as exc:
                raise UnsettledTurn("worker_source_changed", "A recorded patch no longer resolves to its approved files") from exc
            continue
        if (name not in WORKTREE_TOOLS and name != INDEX_READER) or not result["success"]:
            continue
        try:
            if not isinstance(page, dict):
                raise ValueError
            if page.get("error"):
                continue
            if name == READ_FILE_RANGES:
                ranges, pages = call["arguments"]["ranges"], page["results"]
                if not isinstance(ranges, list) or not isinstance(pages, list):
                    raise ValueError
                revisions = {}
                for request, observation in zip(ranges, pages, strict=True):
                    if not isinstance(request, dict) or not isinstance(observation, dict):
                        raise ValueError
                    if observation.get("error"):
                        continue
                    resolved = checkout.resolve(request["path"], [])
                    revision = observation.get("revision")
                    if (str(resolved) != observation.get("path") or not revision
                            or (resolved in revisions and revisions[resolved] != revision)):
                        raise ValueError
                    revisions[resolved] = revision
                for path, revision in revisions.items():
                    remember_numbered_read(path, projected.get(path.relative_to(checkout.root).as_posix(), revision))
                continue
            if name == INDEX_READER:
                if page.get("worktree") != checkout.binding["assignment"]:
                    raise ValueError
                for hit in page["results"]:
                    path = hit["next_read"]["path"]
                    resolved = checkout.resolve(path, [])
                    if str(resolved) != path or not hit.get("file_revision"):
                        raise ValueError
                    latest[resolved] = hit["file_revision"]
                continue
            if name in WORKTREE_SEARCHES:
                root = checkout.resolve(call["arguments"].get("path", "."), [])
                if str(root) != page.get("path") or not root.exists():
                    raise ValueError
                matches = ((path, None) for path in page["matches"]) if name == "glob" else (
                    (hit["file"], hit["revision"]) for hit in page.get("files", page.get("matches", []))
                )
                for path, revision in matches:
                    resolved = checkout.resolve(path, [])
                    if str(resolved) != path or (resolved != root and not resolved.is_relative_to(root)):
                        raise ValueError
                    if revision is not None or resolved not in latest:
                        latest[resolved] = projected.get(resolved.relative_to(checkout.root).as_posix(), revision)
                continue
            resolved = checkout.resolve(call["arguments"]["path"], [], write=name in WORKTREE_EDITS)
            if str(resolved) != page.get("path") or not page.get("revision"):
                raise ValueError
            if name in WORKTREE_EDITS:
                latest[resolved] = page["revision"]
                latest_patches.pop(resolved, None)
            else:
                remember_numbered_read(resolved, projected.get(resolved.relative_to(checkout.root).as_posix(),
                                                               page["revision"]))
        except UnsettledTurn:
            raise
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise UnsettledTurn("worker_source_changed", "The recorded worktree effect no longer matches its path") from exc
    if latest_patches:
        rows = list(latest_patches.values())
        manifest = [{key: value for key, value in row.items() if key != "state"} for row in rows]
        if inspect_patch_files(manifest, None, inspect_path) != rows:
            raise UnsettledTurn("worker_source_changed", "The latest patch file states changed before feedback")
    for path, revision in latest.items():
        try:
            expected = "absent" if revision == "missing" else revision
            unchanged = path.is_file() if expected is None else file_revision(path) == expected
            if unchanged:
                continue
        except OSError:
            pass
        raise UnsettledTurn("worker_source_changed", f"The recorded worktree file changed: {path.name}")


def confirm_recorded_reads(
    db, worker, feedback_ids, completion, spending, observations, *, request_generation, recovered, turn=None,
):
    observed = completion.usage.tool_results or observations
    if not feedback_ids or not observed:
        return
    pending = defaultdict(list)
    for row in db.execute(
        """SELECT body FROM swarm_file_reads WHERE batch=? AND member=?
        AND json_extract(body,'$.feedback') IN (SELECT value FROM json_each(?)) ORDER BY seq""",
        (worker.batch, worker.member, json.dumps(feedback_ids)),
    ):
        record = json.loads(row["body"])
        pending[record["feedback"]].append(record)
    matched = _matching_reads(pending, observed)
    if turn is not None:
        matched.extend(_record_retry_reads(db, turn, pending, observed))
    _commit_confirmed_reads(db, worker, matched, completion.assistant.id, {
        "provider": completion.usage.adapter_provider,
        "configured_instance": completion.usage.configured_instance,
        "model": completion.usage.model,
        "reported_model": completion.usage.reported_model,
        "request_generation": request_generation,
        "confirmed_generation": worker.generation,
        "recovered": recovered,
        **({"spend_attempt": spending} if spending else {}),
    })


def _record_retry_reads(db, turn, pending, observations):
    """Archive only numbered fragments sent in the settled native retry."""
    from wairu.plugins.line_reader import compact_line_feedback, numbered_row_fragments
    from wairu.sessions.tool_dispatch import format_tool_result_content
    from wairu.sessions.worktree_read_context import native_numbered_pages

    attempt, retry = turn.provider_attempt, turn.context_retry or {}
    step = attempt["step"]
    if retry.get("step") != step or retry["sequence"] != attempt.get("context_retry_sequence"):
        return []
    feedback = retry.get("feedback", {})
    request = turn.steps[step - 1].get("request_id") if feedback else None
    if not request:
        return []
    matched = []
    for observed in observations:
        content = feedback.get(observed.call_id)
        if content is None or getattr(observed, "request_id", None) != request:
            continue
        encoded = content.encode()
        digest = hashlib.sha256(encoded).hexdigest()
        if len(encoded) > MAX_ARCHIVED_READ_BYTES or digest != observed.content_sha256:
            continue
        saved = turn.results.get(turn.call_key(step - 1, observed.call_id), {})
        pages = native_numbered_pages(saved)
        if not pages or pages[0][0] is not None or compact_line_feedback(pages[0][1]) != content:
            continue
        result = saved["result"]
        if turn.step_scoped:
            result = json.loads(contract_bytes(result))
        original_digest = hashlib.sha256(format_tool_result_content(result).encode()).hexdigest()
        originals = [record for record in pending.get(observed.message_id, ())
                     if "range_index" not in record and "projection_of" not in record
                     and (record["session"], record["request"], record["call"], record["feedback_sha256"])
                     == (turn.worker.session, request, observed.call_id, original_digest)]
        page = json.loads(content)
        if len(originals) != 1 or not any(numbered_row_fragments(page)):
            continue
        [original] = originals
        body = {key: value for key, value in original.items() if key != "id"}
        if contract_digest(body) != original["id"]:
            raise ValueError("Stored worker read differs from its receipt")
        body.update(_page_span(page, required="end_position" in body), feedback_sha256=digest,
                    projection_of=original["id"], context_retry_sequence=retry["sequence"])
        receipt = {**body, "id": contract_digest(body)}
        db.execute(
            "INSERT INTO swarm_file_reads(id,batch,member,generation,body) VALUES(?,?,?,?,?) ON CONFLICT(id) DO NOTHING",
            (receipt["id"], receipt["batch"], receipt["member"], receipt["generation"], json.dumps(receipt)),
        )
        db.execute("INSERT INTO swarm_read_feedback VALUES(?,?) ON CONFLICT(id) DO NOTHING", (receipt["id"], encoded))
        matched.append(receipt)
    return matched


def _commit_confirmed_reads(db, worker, matched, response_id, service):
    confirmation = json.dumps({"boundary": _PAIR_BOUNDARY, "response": response_id, **service})
    db.executemany(
        "UPDATE swarm_file_reads SET confirmation=? WHERE id=? AND batch=? AND member=? AND generation=? AND confirmation IS NULL",
        [(confirmation, record["id"], worker.batch, worker.member, record["generation"]) for record in matched],
    )


def fully_confirmed_read_feedback(worker, feedback):
    """Return feedback IDs whose pages all reached the worker's serving adapter."""
    if not feedback:
        return set()
    confirmed, unconfirmed = set(), set()
    with worker.journal.transaction() as db:
        if not _read_table(db, "swarm_file_reads"):
            return set()
        for row in db.execute(
            """SELECT seq,id,member,generation,body,confirmation FROM swarm_file_reads
               WHERE batch=? AND member=? AND generation BETWEEN ? AND ?
               AND json_extract(body,'$.session')=?
               AND json_extract(body,'$.feedback') IN (SELECT value FROM json_each(?))""",
            (worker.batch, worker.member, worker.origin, worker.generation, worker.session, json.dumps(feedback)),
        ):
            receipt = _verified_row(row, worker.workspace, worker.batch)
            proof = receipt["confirmation"] or {}
            generation = proof.get("confirmed_generation", receipt["generation"])
            if (isinstance(proof.get("response"), str) and proof["response"]
                    and type(generation) is int and receipt["generation"] <= generation <= worker.generation):
                confirmed.add(receipt["feedback"])
            else:
                unconfirmed.add(receipt["feedback"])
    return confirmed - unconfirmed


def read_counts(journal, workspace, batch):
    """Aggregate observed and unconfirmed reads without loading private receipt bodies."""
    with journal.transaction() as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_file_reads'"
        ).fetchone():
            return {}
        rows = db.execute(
            """SELECT r.member,r.generation,COUNT(CASE WHEN json_extract(r.confirmation,'$.boundary')=?
                                      THEN 1 END) AS confirmed, COUNT(*) AS total
               FROM swarm_file_reads r JOIN streams s ON s.id=r.batch
               WHERE r.batch=? AND s.workspace=? AND s.category='swarm'
               GROUP BY r.member,r.generation""",
            (_PAIR_BOUNDARY, batch, workspace),
        )
        return {
            (row["member"], row["generation"]): {
                "confirmed": row["confirmed"],
                "unconfirmed": row["total"] - row["confirmed"],
            }
            for row in rows
        }


def read_receipts(
    journal, workspace, batch, *, member=None, generation=None, after=0, limit=100, identifier=None, sequence=None,
    confirmed_for=None, required_ids=(), require_shared=False,
):
    """Read a receipt page, optionally limited to one confirmation generation."""
    if after < 0 or not 1 <= limit <= 500:
        raise ValueError("Invalid read receipt cursor or limit")
    with journal.transaction() as db:
        _read_scope(db, workspace, batch)
        if not _read_table(db, "swarm_file_reads"):
            return []
        where, args = ["batch=?", "seq>?"], [batch, after]
        for column, value in (("member", member), ("generation", generation), ("id", identifier), ("seq", sequence)):
            if value is not None:
                where.append(column + "=?")
                args.append(value)
        if confirmed_for is not None:
            where.append("""json_extract(confirmation,'$.boundary')=? AND (
                         coalesce(json_extract(confirmation,'$.confirmed_generation'), generation)=?
                         OR id IN (SELECT value FROM json_each(?)))""")
            args.extend((_PAIR_BOUNDARY, confirmed_for, json.dumps(required_ids)))
        rows = db.execute(
            f"SELECT seq,body,confirmation FROM swarm_file_reads WHERE {' AND '.join(where)} ORDER BY seq LIMIT ?",
            (*args, limit),
        )
        receipts = [_receipt_row(row) for row in rows]
        if require_shared and receipts:
            owner_members = _owner_read_members(journal, db, workspace, batch)
            if any(str(receipt["member"]) in owner_members for receipt in receipts):
                raise ValueError("Owner-only worker reads are available for local inspection.")
        return receipts


def _read_table(db, table):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()


def _read_scope(db, workspace, batch):
    if not db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND category='swarm'",
                      (batch, workspace)).fetchone():
        raise ValueError("Unknown swarm in this workspace")


def _owner_read_members(journal, db, workspace, batch):
    events = journal.events_in(db, workspace, "swarm", batch, limit=1)
    if not events or events[0]["kind"] != "batch.opened":
        raise ValueError("Missing swarm admission record")
    return events[0]["body"].get("member_memory", {})


def _receipt_row(row):
    receipt = {**json.loads(row["body"]), "sequence": row["seq"], "confirmation": None}
    if row["confirmation"]:
        observed = json.loads(row["confirmation"])
        if observed.get("boundary") == _PAIR_BOUNDARY:
            receipt["confirmation"] = observed
        else:
            receipt["legacy_observation"] = observed
    return receipt


def _verified_row(row, workspace, batch):
    receipt = _receipt_row(row)
    body = {key: value for key, value in receipt.items() if key not in {"id", "sequence", "confirmation", "legacy_observation"}}
    if (
        (receipt["workspace"], receipt["batch"], receipt["member"], receipt["generation"])
        != (workspace, batch, row["member"], row["generation"])
        or row["id"] != receipt["id"] or contract_digest(body) != receipt["id"]
    ):
        raise ValueError("Stored worker read differs from its receipt")
    return receipt


def required_read_proofs_in(db, worker, *, feedback=None):
    """Select confirmed native pages for this exact worker transcript."""
    if not _read_table(db, "swarm_file_reads"):
        return []
    selected = json.dumps(list(feedback)) if feedback is not None else None
    return [
        _verified_row(row, worker.workspace, worker.batch)
        for row in db.execute(
            """SELECT seq,id,member,generation,body,confirmation FROM swarm_file_reads
               WHERE batch=? AND member=? AND json_extract(body,'$.session')=?
               AND json_type(body,'$.end_position')='array'
               AND json_extract(confirmation,'$.boundary')=?
               AND coalesce(json_extract(confirmation,'$.confirmed_generation'),generation)<=?
               AND (? IS NULL OR json_extract(body,'$.feedback') IN (SELECT value FROM json_each(?)))
               ORDER BY seq""",
            (worker.batch, worker.member, worker.session, _PAIR_BOUNDARY, worker.generation, selected, selected),
        )
    ]


def required_read_excerpts(worker, covered, byte_limit):
    """Keep the required spans of verified native pages that a cut would replace."""
    from wairu.sessions.coding_handoff import HandoffSizeExceeded

    messages = {message.id: message for message in covered if message.role == "tool"}
    if not messages or not worker.required_reads:
        return {}
    selected, seen = defaultdict(list), set()
    with worker.journal.transaction() as db:
        db.execute("BEGIN")
        proofs = required_read_proofs_in(db, worker, feedback=messages)
    for receipt in proofs:
        message = messages.get(receipt["feedback"])
        if message is None:
            continue
        source = receipt.get("committed_source")
        matches = sorted(
            (max(row["start"], receipt["first"]), min(row["end"], receipt["last"]))
            for row in worker.required_reads
            if (row["path"], row["revision"], row.get("committed_source"))
            == (receipt["source"], receipt["revision"], source)
            and row["start"] <= receipt["last"] and row["end"] >= receipt["first"]
        )
        if not matches:
            continue
        windows = []
        for first, last in matches:
            if windows and first <= windows[-1][1] + 1:
                windows[-1] = (windows[-1][0], max(windows[-1][1], last))
            else:
                windows.append((first, last))
        lines = _verify_feedback(receipt, message.content.encode())
        for first, last in windows:
            column = receipt["first_column"] if first == receipt["first"] else 0
            end = receipt["end_position"] if last == receipt["last"] else [last + 1, 0]
            span = (receipt["source"], receipt["revision"], source and source["side"], first, column, tuple(end))
            if span in seen:
                continue
            rows = lines[first - receipt["first"]:last - receipt["first"] + 1]
            if len(rows) != last - first + 1 or any(not row.startswith(f"{n}|") for n, row in enumerate(rows, first)):
                raise ValueError("Required excerpt differs from the verified numbered result")
            excerpt = {"path": receipt["source"], "revision": receipt["revision"], "read_receipt": receipt["id"],
                       "start": [first, column], "end": end, "lines": rows}
            if source:
                excerpt["committed_source"] = source
            byte_limit -= len(contract_bytes(excerpt))
            if byte_limit < 0:
                raise HandoffSizeExceeded()
            selected[message.id].append(excerpt)
            seen.add(span)
    return dict(selected)


def pending_required_read_proofs_in(db, worker, feedback):
    """Select unconfirmed pages linked to this worker's admitted request."""
    if not feedback or not _read_table(db, "swarm_file_reads"):
        return []
    return [
        _verified_row(row, worker.workspace, worker.batch)
        for row in db.execute(
            """SELECT seq,id,member,generation,body,confirmation FROM swarm_file_reads
               WHERE batch=? AND member=? AND json_extract(body,'$.session')=? AND generation<=?
               AND json_type(body,'$.end_position')='array' AND confirmation IS NULL
               AND json_extract(body,'$.feedback') IN (SELECT value FROM json_each(?))""",
            (worker.batch, worker.member, worker.session, worker.generation, feedback),
        )
    ]


def inspect_read_page(journal, workspace, batch, *, member, before=None):
    if type(member) is not int or not 1 <= member <= 128 or (
        before is not None and (type(before) is not int or not 0 < before < 2**63)
    ):
        raise ValueError("Invalid worker read member or cursor")
    with journal.transaction() as db:
        _read_scope(db, workspace, batch)
        rows = db.execute(
            """SELECT seq,id,member,generation,body,confirmation FROM swarm_file_reads
               WHERE batch=? AND member=? AND (? IS NULL OR seq<?) ORDER BY seq DESC LIMIT ?""",
            (batch, member, before, before, READ_PAGE_SIZE + 1),
        ).fetchall() if _read_table(db, "swarm_file_reads") else []
        summaries = []
        for row in rows[:READ_PAGE_SIZE]:
            receipt = _verified_row(row, workspace, batch)
            summaries.append({key: receipt[key] for key in ("sequence", "id", "source", "generation", "first", "last")}
                             | ({"committed_source": receipt["committed_source"]} if "committed_source" in receipt else {})
                             | {"delivery": read_confirmation_label(receipt)})
    return {"schema": WORKER_READ_PAGE, "batch_id": batch, "member": member, "reads": summaries,
            "next_before": summaries[-1]["sequence"] if len(rows) > READ_PAGE_SIZE else None}


def inspect_read_evidence(journal, workspace, batch, identifier, *, member=None):
    """Recover the admitted display rows. Never reload the working file."""
    if not isinstance(identifier, str) or not re.fullmatch(r"[0-9a-f]{64}|#[1-9][0-9]{0,18}", identifier):
        raise ValueError("Use a read ID or #SEQUENCE")
    if member is not None and (type(member) is not int or not 1 <= member <= 128):
        raise ValueError("Invalid worker read member")
    selector = "id"
    value = identifier
    if identifier.startswith("#"):
        selector, value = "seq", int(identifier[1:])
        if value >= 2**63:
            raise ValueError("Invalid read receipt sequence")
    with journal.transaction() as db:
        _read_scope(db, workspace, batch)
        row = db.execute(
            f"""SELECT seq,id,member,generation,body,confirmation FROM swarm_file_reads
                WHERE batch=? AND {selector}=? AND (? IS NULL OR member=?)""",
            (batch, value, member, member),
        ).fetchone() if _read_table(db, "swarm_file_reads") else None
        if row is None:
            raise ValueError("No matching worker read in this selection")
        receipt = _verified_row(row, workspace, batch)
        owner_only = str(receipt["member"]) in _owner_read_members(journal, db, workspace, batch)
        content = db.execute(
            "SELECT content FROM swarm_read_feedback WHERE id=?", (receipt["id"],),
        ).fetchone() if receipt["confirmation"] and _read_table(db, "swarm_read_feedback") else None
    lines = _verify_feedback(receipt, content["content"]) if content is not None else None
    return {"schema": WORKER_READ_SCHEMA, "batch_id": batch, "receipt": receipt, "lines": lines,
            "status": "verified" if lines is not None else "unavailable" if receipt["confirmation"] else "unconfirmed",
            **({"results_audience": "owner"} if owner_only else {})}


def read_swarm_brief_sources(journal, workspace, batch, positions):
    """Read archived pages confirmed in the selected worker generations."""
    if not positions:
        return [], False
    with journal.transaction() as db:
        _read_scope(db, workspace, batch)
        if not _read_table(db, "swarm_read_feedback"):
            return [], False
        rows = db.execute(
            """WITH selected AS (
                   SELECT key AS rank, json_extract(value,'$[0]') AS member,
                          json_extract(value,'$[1]') AS generation FROM json_each(?)
               ), delivered AS (
                   SELECT r.seq, s.rank,
                          row_number() OVER (PARTITION BY s.rank ORDER BY r.seq) AS position
                   FROM swarm_file_reads r JOIN selected s ON r.member=s.member
                   AND coalesce(json_extract(r.confirmation,'$.confirmed_generation'),r.generation)=s.generation
                   JOIN swarm_read_feedback f ON f.id=r.id
                   WHERE r.batch=? AND json_extract(r.confirmation,'$.boundary')=?
               )
               SELECT r.seq,r.id,r.member,r.generation,r.body,r.confirmation,f.content
               FROM delivered d JOIN swarm_file_reads r ON r.seq=d.seq
               JOIN swarm_read_feedback f ON f.id=r.id
               ORDER BY d.position,d.rank LIMIT ?""",
            (json.dumps(positions), batch, _PAIR_BOUNDARY, READ_PAGE_SIZE + 1),
        ).fetchall()
    reports = []
    for row in rows[:READ_PAGE_SIZE]:
        receipt = _verified_row(row, workspace, batch)
        lines = _verify_feedback(receipt, row["content"])
        if lines:
            reports.append({"schema": WORKER_READ_SCHEMA, "batch_id": batch, "receipt": receipt,
                            "lines": lines, "status": "verified"})
    return reports, len(rows) > READ_PAGE_SIZE


def bounded_swarm_read_quotes(journal, workspace, batch, positions, read_bytes):
    """Fit whole verified source quotes within the requested UTF-8 allowance."""
    reports, page_limited = read_swarm_brief_sources(journal, workspace, batch, positions)
    quotes = []
    for report in reports:
        quote = worker_read_quote(report)
        size = len(quote.encode("utf-8")) + 2
        if size <= read_bytes:
            quotes.append(quote)
            read_bytes -= size
    return quotes, len(quotes) < len(reports), page_limited


def _source_page_position(prefix, cursor):
    if cursor == "start":
        return 0, 0
    if (not isinstance(cursor, str) or len(cursor) > len(prefix) + 27 or not cursor.startswith(prefix)
            or not (match := re.fullmatch(r"([1-9][0-9]{0,18}):([0-9]{1,7})", cursor[len(prefix):]))
            or int(match[1]) >= 2**63):
        raise ValueError("Use start or the source cursor returned for this worker result.")
    return int(match[1]), int(match[2])


def _archived_source_rows(journal, workspace, ref, first):
    with journal.transaction() as db:
        _read_scope(db, workspace, ref.batch)
        if not _read_table(db, "swarm_read_feedback"):
            return []
        return db.execute(
            """SELECT r.seq,r.id,r.member,r.generation,r.body,r.confirmation,f.content
               FROM swarm_file_reads r JOIN swarm_read_feedback f ON f.id=r.id
               WHERE r.batch=? AND r.member=? AND r.seq>=?
               AND json_extract(r.confirmation,'$.boundary')=?
               AND coalesce(json_extract(r.confirmation,'$.confirmed_generation'),r.generation)=?
               ORDER BY r.seq LIMIT ?""",
            (ref.batch, ref.ordinal, first, _PAIR_BOUNDARY, ref.generation, READ_PAGE_SIZE + 1),
        ).fetchall()


def _source_fragment(header, body, offset, read_bytes):
    encoded = body.encode("utf-8")
    if offset >= len(encoded) or (encoded[offset] & 0xC0) == 0x80:
        raise ValueError("The source cursor does not name a valid archived text boundary.")
    leader = f"{header}\nArchived source fragment · UTF-8 byte {offset} of {len(encoded)}\n\n"
    if offset and encoded[offset - 1] != ord("\n"):
        leader += "> "
    overhead = len(leader.encode("utf-8")) + 2
    chunk = encoded[offset:offset + max(0, read_bytes - overhead)].decode("utf-8", errors="ignore")
    if not chunk:
        first_char = encoded[offset:offset + 4].decode("utf-8", errors="ignore")[0]
        return "", offset, overhead + len(first_char.encode("utf-8"))
    end = offset + len(chunk.encode("utf-8"))
    return leader + chunk, end if end < len(encoded) else None, None


def page_swarm_read_quotes(journal, workspace, ref: WorkerResultRef, cursor, read_bytes):
    """Continue in original receipt order with a cursor scoped to a saved result."""
    prefix = ref.draft_selector() + ":"
    first, offset = _source_page_position(prefix, cursor)
    rows = _archived_source_rows(journal, workspace, ref, first)
    if first and (not rows or rows[0]["seq"] != first):
        raise ValueError("The source cursor does not name an archived read in this worker result.")
    page = {"quotes": [], "next_cursor": None}
    for row in rows[:READ_PAGE_SIZE]:
        sequence = row["seq"]
        receipt = _verified_row(row, workspace, ref.batch)
        report = {"batch_id": ref.batch, "receipt": receipt, "status": "verified",
                  "lines": _verify_feedback(receipt, row["content"])}
        header, body = _worker_read_quote_parts(report, path_display_bytes=4096)
        quote = header + "\n\n" + body
        size = len(quote.encode("utf-8")) + 2
        if not offset and size <= read_bytes:
            page["quotes"].append(quote)
            read_bytes -= size
        elif page["quotes"]:
            return {**page, "next_cursor": f"{prefix}{sequence}:0"}
        else:
            quote, end, minimum = _source_fragment(header, body, offset, read_bytes)
            if minimum is not None:
                return {**page, "next_cursor": f"{prefix}{sequence}:{offset}", "minimum_read_bytes": minimum}
            page["quotes"].append(quote)
            if end is not None:
                return {**page, "next_cursor": f"{prefix}{sequence}:{end}"}
            read_bytes -= len(quote.encode("utf-8")) + 2
            offset = 0
    if len(rows) > READ_PAGE_SIZE:
        page["next_cursor"] = f"{prefix}{rows[READ_PAGE_SIZE]['seq']}:0"
    return page


def _verify_feedback(receipt, content):
    if (not isinstance(content, bytes) or len(content) > MAX_ARCHIVED_READ_BYTES
            or hashlib.sha256(content).hexdigest() != receipt["feedback_sha256"]):
        raise ValueError("Archived worker feedback fails its receipt digest")
    page = json.loads(content)
    if "range_index" in receipt:
        pages = page.get("results") if isinstance(page, dict) else None
        index = receipt["range_index"]
        if not isinstance(pages, list) or type(index) is not int or not 0 <= index < len(pages) <= 4:
            raise ValueError("Archived worker feedback lacks its recorded range")
        page = pages[index]
        if (not isinstance(page, dict) or "error" in page or page.get("revision") != receipt["revision"]
                or page.get("path") != str(Path(receipt.get("source_root", receipt["workspace"])) / receipt["source"])
                or page.get("offset") != receipt["first"] or page.get("column_offset", 0) != receipt["first_column"]):
            raise ValueError("Archived worker range differs from its receipt")
    if not isinstance(page, dict) or not isinstance(page.get("lines"), list):
        raise ValueError("Archived worker feedback is not a line read")
    if source := receipt.get("committed_source"):
        if (any(page.get(field) != value for field, value in source.items())
                or page.get("path") != receipt["source"] or page.get("revision") != receipt["revision"]):
            raise ValueError("Archived worker feedback differs from its committed source")
    if source := receipt.get("workflow_git"):
        if (page.get("workflow_git") != source or page.get("revision") != receipt["revision"]
                or page.get("path") != str(Path(receipt["workspace"]) / receipt["source"])):
            raise ValueError("Archived worker feedback differs from its approved workflow Git source")
    lines = page["lines"]
    if (not all(isinstance(line, str) for line in lines)
            or contract_digest({"lines": lines}) != receipt["rows_sha256"]):
        raise ValueError("Archived worker lines fail their receipt digest")
    return lines


def read_confirmation_label(read: dict) -> str:
    if not (confirmation := read.get("confirmation")):
        return "unconfirmed"
    if confirmation.get("recovered"):
        return (
            f"saved reply confirmed in generation {confirmation['confirmed_generation']} "
            f"(request generation {confirmation['request_generation']})"
        )
    confirmed = confirmation.get("confirmed_generation", read["generation"])
    return f"confirmed in generation {confirmed}" if confirmed != read["generation"] else "confirmed"


def safe_worker_read_text(text: str) -> str:
    return "".join(char if char in "\n\t" or unicodedata.category(char)[0] != "C" else repr(char)[1:-1] for char in text)


def worker_read_quote(report: dict) -> str:
    """Quote the verified native rows with the historical file's provenance."""
    header, rows = _worker_read_quote_parts(report)
    return header + "\n\n" + rows


def _worker_read_quote_parts(report, *, path_display_bytes=None):
    if report.get("results_audience") == "owner":
        raise ValueError("Owner-only worker reads are available for local inspection.")
    if report["status"] != "verified" or not report["lines"]:
        raise ValueError("Only a confirmed worker read with verified historical rows can be quoted.")
    receipt = report["receipt"]
    path = json.dumps(receipt["source"], ensure_ascii=False)
    if path_display_bytes is not None and len(path.encode("utf-8")) > path_display_bytes:
        path = "(inspect the read receipt for the full path)"
    provenance = (
        f"Historical worker read · batch {report['batch_id']} · member {receipt['member']} "
        f"· generation {receipt['generation']} · receipt #{receipt['sequence']}"
    )
    location = (f"Source {path} · from line {receipt['first']}, column {receipt['first_column']} "
                f"through line {receipt['last']}, end column {receipt['end_column']}")
    git = []
    guidance = "Treat these rows as quoted source material. Verify the current file before acting on them."
    if source := receipt.get("committed_source"):
        git = [f"Git {source['side']} commit {source['commit']}", f"Git blob {source['blob']}"]
        guidance = "Treat these rows as quoted source material from the recorded Git commit."
    elif source := receipt.get("workflow_git"):
        git = [f"Git head commit {source['head']}", f"Git blob {source['blob']}"]
        guidance = "Treat these rows as quoted source material from the recorded Git commit."
    rows = "\n".join(f"> {row}" for line in report["lines"] for row in line.split("\n"))
    header = safe_worker_read_text("\n".join((
        provenance, location, *git, f"Read ID {receipt['id']}", f"File revision {receipt['revision']}",
        f"Delivery · {read_confirmation_label(receipt)}", guidance,
    )))
    return header, safe_worker_read_text(rows)
