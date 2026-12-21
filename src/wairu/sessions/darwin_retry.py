"""Review and authorize an interrupted Darwin request from a companion."""

import json

from pydantic_core import PydanticSerializationError, to_jsonable_python

from wairu.sessions.darwin_attempts import format_darwin_attempt_failure
from wairu.sessions.darwin_shared_review import load_review_turn
from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts
from wairu.sessions.journal import JournalConflict, contract_digest

SHARED_PROVIDER_RETRY = "darwin_shared_provider_retry"
REQUEST_PIN = "darwin_provider_request"
RETRY_AUTHORIZATION = "darwin_provider_retry_authorization"
RETRY_AUTHORIZED_EVENT = "darwin.provider_retry_authorized"
RESEND_OF = "darwin_provider_resend_of"
HEADLESS_BUFFERED_RETRY = "headless_pin_buffered_requests"
HEADLESS_BUFFERED_RETRY_BYTES = "headless_buffered_retry_bytes"
TERMINAL_RETRY = "repl_pin_provider_requests"
TERMINAL_RETRY_BYTES = "repl_provider_retry_bytes"
PINNED_DECISION_PHASES = frozenset({"plan", "think"})
BUFFERED_SOURCE_PIN = "darwin_buffered_source_pin"
BUFFERED_SOURCE_BLOCK = "darwin_buffered_source_block"
STREAM_SOURCE_PIN = "darwin_stream_source_pin"
STREAM_SOURCE_BLOCK = "darwin_stream_source_block"
TERMINAL_SOURCE_PIN = "darwin_terminal_source_pin"
TERMINAL_SOURCE_BLOCK = "darwin_terminal_source_block"


def pin_headless_buffered_requests(config, *, default=False):
    value = config.get(HEADLESS_BUFFERED_RETRY, default)
    if type(value) is not bool:
        raise ValueError(f"[wairu.darwin].{HEADLESS_BUFFERED_RETRY} must be a boolean.")
    return value


def pin_terminal_requests(config, *, default=False):
    value = config.get(TERMINAL_RETRY, default)
    if type(value) is not bool:
        raise ValueError(f"[wairu.darwin].{TERMINAL_RETRY} must be a boolean.")
    return value


def _request_retry_limit(config, key):
    limit = config.get(key, 2097152)
    if type(limit) is not int or limit < 0:
        raise ValueError(f"[wairu.darwin].{key} must be a non-negative integer.")
    return limit


def headless_stream_retry_limit(config):
    return _request_retry_limit(config, "headless_stream_retry_bytes")


def headless_buffered_retry_limit(config):
    return _request_retry_limit(config, HEADLESS_BUFFERED_RETRY_BYTES)


def terminal_retry_limit(config):
    return _request_retry_limit(config, TERMINAL_RETRY_BYTES)


def encode_headless_request(wire, *, limit, allowed):
    if not limit:
        return None
    try:
        payload = {**to_jsonable_python({key: value for key, value in wire.items() if key != "context"}),
                   "context": [message.model_dump(mode="json") for message in wire["context"]]}
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    except (PydanticSerializationError, AttributeError, KeyError, TypeError, ValueError):
        return None
    return encoded if len(encoded) <= limit and allowed(payload) else None


def save_headless_request(db, turn, attempt, iteration, payload):
    # Keep the original table so older stream checkpoints can still be resumed.
    db.execute("""
        CREATE TABLE IF NOT EXISTS darwin_headless_stream_requests (
            turn TEXT PRIMARY KEY REFERENCES streams(id) ON DELETE CASCADE,
            attempt INTEGER NOT NULL, iteration INTEGER NOT NULL, payload BLOB NOT NULL
        )
    """)
    db.execute("""
        INSERT INTO darwin_headless_stream_requests (turn, attempt, iteration, payload)
        VALUES (?, ?, ?, ?) ON CONFLICT(turn) DO UPDATE SET
        attempt=excluded.attempt, iteration=excluded.iteration, payload=excluded.payload
    """, (turn, attempt, iteration, payload))


def _has_headless_requests(db):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='darwin_headless_stream_requests'").fetchone()


def load_headless_request(writer, attempt, iteration, limit):
    from llmcore.models import Message, Tool

    with writer.journal.transaction() as db:
        if not _has_headless_requests(db):
            return None
        row = db.execute("""
            SELECT payload FROM darwin_headless_stream_requests
            WHERE turn=? AND attempt=? AND iteration=? AND length(payload)<=?
        """, (writer.id, attempt, iteration, limit)).fetchone()
    if row is None:
        return None
    try:
        payload = json.loads(row[0])
        payload["context"] = [Message.model_validate(message) for message in payload["context"]]
        if payload.get("tools") is not None:
            payload["tools"] = [Tool.model_validate(tool) for tool in payload["tools"]]
        return payload
    except (KeyError, TypeError, ValueError):
        return None


def discard_headless_request(db, turn, attempt=None):
    if _has_headless_requests(db):
        db.execute("DELETE FROM darwin_headless_stream_requests WHERE turn=? AND (? IS NULL OR attempt<=?)",
                   (turn, attempt, attempt))


def provider_request_digest(provider, instance, model, phase, wire):
    """Hash provider input while ignoring regenerated message bookkeeping."""
    try:
        messages = [message.model_dump(mode="json", include={"role", "content", "metadata", "tool_call_id", "tool_calls"})
                    for message in wire["context"]]
        options = to_jsonable_python({key: value for key, value in wire.items() if key != "context"})
    except (PydanticSerializationError, AttributeError, KeyError, TypeError, ValueError):
        return None
    return contract_digest({"provider": provider, "instance": instance, "model": model, "phase": phase,
                            "messages": messages, "options": options})


def retry_candidate(turn):
    if not turn.pending or not turn.opening.get(SHARED_PROVIDER_RETRY):
        return None
    attempt = turn.unconfirmed_provider_attempt
    if attempt is None or attempt not in turn.provider_request_pins or not turn.attempts[attempt].get("phase"):
        return None
    limit = turn.opening.get("max_model_attempts")
    if limit is not None and len(turn.attempts) >= limit:
        return None
    try:
        turn.check_resume_boundary()
    except ValueError:
        return None
    return attempt


def _read_turn(journal, workspace, turn_id):
    with journal.transaction() as db:
        db.execute("BEGIN")
        return load_review_turn(journal, workspace, turn_id, db)


def read_darwin_provider_retry(journal, workspace, turn_id, at):
    """Retrieve an exact saved consent, including after the owner consumed it."""
    return _read_turn(journal, workspace, turn_id).provider_retry_authorizations.get(at)


def inspect_darwin_provider_retry(journal, workspace, turn_id):
    from wairu.sessions.darwin_verifier_job import pending_verifier_job_status

    turn = _read_turn(journal, workspace, turn_id)
    live = turn.recovery_coordinator.claimed()
    status = turn.status()
    attempt = turn.unconfirmed_provider_attempt if turn.pending else None
    active = turn.pending_shared_provider_retry
    candidate = retry_candidate(turn)
    return {
        "engine": "darwin", "turn_id": turn_id, "through_seq": turn.writer.tail,
        "state": status["state"], "coordinator_active": live,
        "provider": status["provider"], "model": status["model"],
        "shared_retry": turn.opening.get(SHARED_PROVIDER_RETRY) is True,
        "unconfirmed_attempt": attempt,
        "attempt_phase": turn.attempts.get(attempt, {}).get("phase"),
        "authorization": active,
        "retry_at": turn.writer.tail if candidate is not None and not live and active is None else None,
        **({"provider_failure": failure} if (failure := status.get("provider_failure")) else {}),
        **pending_verifier_job_status(turn),
        **({"last_stale_file_review": stale} if (stale := status.get("last_stale_file_review")) else {}),
        **({"resolvable_shell": shell} if (shell := status.get("resolvable_shell")) else {}),
        **({"shell_owner_observation": observation} if (observation := status.get("shell_owner_observation")) else {}),
    }


def authorize_darwin_provider_retry(journal, workspace, turn_id, at):
    turn = _read_turn(journal, workspace, turn_id)
    if saved := turn.provider_retry_authorizations.get(at):
        return saved
    owner = DarwinVerifierReceipts(turn.writer.parent, journal=journal, workspace=workspace).writer
    with owner.claim(), journal.transaction(write=True) as db:
        turn = load_review_turn(journal, workspace, turn_id, db)
        if saved := turn.provider_retry_authorizations.get(at):
            return saved
        if turn.writer.tail != at:
            raise JournalConflict("The Darwin turn changed. Inspect /recovery again before authorizing a resend.")
        if turn.pending_shared_provider_retry or (attempt := retry_candidate(turn)) is None:
            raise JournalConflict("This Darwin turn has no request available for a new shared resend authorization.")
        body = {"at": at, "attempt": attempt, "attempt_at": turn.attempt_sequences[attempt]}
        sequence = journal.append_in_transaction(
            db, stream=turn_id, workspace=workspace, parent=turn.writer.parent, category=turn.writer.category,
            expected_tail=at, command=f"darwin.retry/{at}", kind="darwin.checkpoint", body={RETRY_AUTHORIZATION: body},
        )
    return {"engine": "darwin", "turn_id": turn_id, "sequence": sequence, **body}


def format_darwin_provider_retry(snapshot, *, can_authorize, surface="observer"):
    from wairu.sessions.foreground_jobs import format_foreground_job

    lines = [f"Darwin turn {snapshot['turn_id']} · {snapshot['state']} · journal #{snapshot['through_seq']}",
             f"Model {snapshot['provider']}:{snapshot['model']}."]
    if snapshot["coordinator_active"]:
        lines.append("The owning client is active.")
    if job := snapshot.get("verifier_job_id"):
        lines.append(format_foreground_job(job, snapshot.get("verifier_job_observation")))
    if stale := snapshot.get("last_stale_file_review"):
        lines.append(f"File review for {stale['tool']} became stale before dispatch at #{stale['sequence']}.")
    if (effect := snapshot.get("resolvable_shell")) and surface == "cli" and not snapshot["coordinator_active"]:
        lines.append("The reviewed shell command has no confirmed exit.")
        lines.append(f"wairu turn resolve-shell {snapshot['turn_id']} {effect} --at {snapshot['through_seq']} "
                     "--result RESULT.json")
        lines.append('Use --unknown "REASON" in place of the result file if the exit is uncertain.')
    if shell := snapshot.get("shell_owner_observation"):
        lines.append(f"Operator shell observation recorded at #{shell['sequence']} · {shell['outcome']}.")
    if failure := snapshot.get("provider_failure"):
        lines.append(format_darwin_attempt_failure(failure))
    if attempt := snapshot["unconfirmed_attempt"]:
        phase = f" · {snapshot['attempt_phase']}" if snapshot["attempt_phase"] else ""
        lines.append(f"Model attempt {attempt}{phase} · reply unconfirmed.")
        if saved := snapshot["authorization"]:
            lines.append(f"Resend authorized at journal #{saved['sequence']}. Resume from the original owner client.")
        elif can_authorize and (at := snapshot["retry_at"]):
            command = (f"wairu turn retry-provider {snapshot['turn_id']} --at {at}" if surface == "cli" else f"/retry-provider {at}")
            lines.append(f"{command} authorizes one matching resend. The earlier request may have incurred charges.")
        elif not snapshot["coordinator_active"]:
            lines.append("Inspect the pending attempt from the original owner client.")
    return "\n".join(lines)
