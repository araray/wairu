"""Recovery of an accepted OpenAI operation from the private coding journal."""

import asyncio
import json
import sqlite3

from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.swarm_routes import MemberRoute, split_worker_route, worker_grant


def stored_response_worker(worker):
    return bool(worker and worker.engine is None and worker.native_stream and not worker.guarded
                and isinstance(worker.route, MemberRoute) and worker.route.provider == "openai")


def worker_stored_response_opening(worker):
    events = worker.journal.events(worker.workspace, "swarm", worker.batch, limit=1)
    if not events or events[0]["kind"] != "batch.opened":
        raise JournalConflict("The native worker has no recorded batch admission")
    return stored_response_opening(events[0]["body"].get("worker_checkpoint", {}))


def stored_response_opening(protocol):
    enabled = protocol.get("recover_openai_stored_responses", False)
    if type(enabled) is not bool:
        raise ValueError("wairu.protocol.recover_openai_stored_responses must be a boolean")
    return {"recover_openai_stored_responses": True} if enabled else {}


def stored_response_route(client, turn, attempt, options, *, provider, model):
    from llmcore.exceptions import ConfigError

    if (not turn.opened.get("recover_openai_stored_responses") or turn.budget_id
            or not attempt or not attempt.get("stream") or options.get("context_recovery") is not None):
        return None
    route = options.get("route_options") or {}
    if any(route.get(key) is not None for key in ("pool", "lane", "profile", "complexity", "routing")):
        return None
    preview = getattr(client, "preview_stored_response_destination", None)
    if not callable(preview):
        return None
    try:
        worker = getattr(turn, "worker", None)
        if worker is not None:
            if not stored_response_worker(worker):
                return None
            member = worker.route
            selected = preview(member.instance, target=member.target, model_name=member.model)
            if selected and selected.revision != member.destination_revision:
                return None
        elif turn.category == "coding":
            selected = preview(options.get("provider") or provider, target=route.get("target"),
                               model_name=options.get("model") or model)
        else:
            return None
    except (ConfigError, ValueError):
        return None
    if selected:
        return MemberRoute(worker_grant(selected.instance, selected.model, None), selected.provider,
                           selected.instance, selected.revision)
    return None


def validate_stored_response_route(value):
    route = MemberRoute(**value)
    grant_instance, _, effort = split_worker_route(route.grant)
    if (route.provider != "openai" or not route.destination_revision or route.openrouter_quote or effort is not None
            or grant_instance != route.instance):
        raise ValueError("Invalid saved OpenAI response destination")
    return route


def _verify_checkpoint(attempt, checkpoint):
    route = validate_stored_response_route(attempt["stored_response_route"])
    binding = attempt["completion"]
    if (checkpoint["version"] != 1 or checkpoint["target"] != route.target
            or checkpoint["operation"]["destination"] != route.destination_revision
            or checkpoint["pin"] != binding["session"] or checkpoint["key"] != binding["key"]):
        raise ValueError("The OpenAI checkpoint differs from the recorded provider attempt")
    if "worker_generation" in attempt and (
        checkpoint.get("scheduled") is not True or any(
            item["message_id"] not in attempt["observe_results"] for item in checkpoint.get("tool_results", ())
        )
    ):
        raise ValueError("The accepted OpenAI response differs from the worker's scheduled feedback")
    return route


def _write_checkpoint(turn, attempt, checkpoint):
    _verify_checkpoint(attempt, checkpoint)
    with turn.journal.write_receipts() as db:
        worker = getattr(turn, "worker", None)
        if worker is not None:
            worker.require_current(db)
        owner = db.execute("""
            SELECT 1 FROM streams s JOIN events a ON a.stream=s.id
            WHERE s.id=? AND s.workspace=? AND s.category=? AND a.seq=? AND a.kind='attempt.started'
            AND NOT EXISTS (SELECT 1 FROM events e WHERE e.stream=s.id AND e.seq>a.seq
                            AND e.kind IN ('attempt.started', 'attempt.owner_retry', 'turn.closed'))
        """, (turn.id, turn.workspace, turn.category, attempt["sequence"])).fetchone()
        if owner is None:
            raise JournalConflict("The OpenAI checkpoint no longer belongs to the active attempt")
        db.execute("""
            CREATE TABLE IF NOT EXISTS coding_openai_response_checkpoints (
                stream TEXT NOT NULL, attempt_seq INTEGER NOT NULL, digest TEXT NOT NULL, checkpoint TEXT NOT NULL,
                PRIMARY KEY (stream, attempt_seq),
                FOREIGN KEY (stream, attempt_seq) REFERENCES events(stream, seq) ON DELETE CASCADE
            ) WITHOUT ROWID
        """)
        # The journal itself fences retries, including writes by a client
        # version that predates stored response recovery.
        db.execute("""
            CREATE TRIGGER IF NOT EXISTS fence_coding_openai_response BEFORE INSERT ON events
            WHEN NEW.kind IN ('attempt.started', 'attempt.owner_retry', 'attempt.idle_retry', 'attempt.throttled_retry',
                              'attempt.undispatched_retry', 'attempt.capacity_retry')
                 AND EXISTS (SELECT 1 FROM coding_openai_response_checkpoints WHERE stream=NEW.stream)
            BEGIN
                SELECT RAISE(ABORT, 'Resume the accepted OpenAI response before another provider attempt');
            END
        """)
        db.execute("""
            CREATE TRIGGER IF NOT EXISTS retire_coding_openai_response AFTER INSERT ON events
            WHEN NEW.kind IN ('attempt.settled', 'attempt.reconciled', 'turn.closed', 'turn.archived')
            BEGIN
                DELETE FROM coding_openai_response_checkpoints WHERE stream=NEW.stream;
            END
        """)
        digest = contract_digest(checkpoint)
        db.execute("""
            INSERT INTO coding_openai_response_checkpoints (stream, attempt_seq, digest, checkpoint)
            VALUES (?, ?, ?, ?) ON CONFLICT(stream, attempt_seq) DO NOTHING
        """, (turn.id, attempt["sequence"], digest, json.dumps(checkpoint, ensure_ascii=False)))
        if db.execute("SELECT digest FROM coding_openai_response_checkpoints WHERE stream=? AND attempt_seq=?",
                      (turn.id, attempt["sequence"])).fetchone()[0] != digest:
            raise JournalConflict("The active OpenAI response already has a different checkpoint")


async def record_stored_response(turn, attempt, checkpoint):
    from llmcore.exceptions import StreamCompletionUnconfirmed

    try:
        await asyncio.to_thread(_write_checkpoint, turn, attempt, checkpoint)
    except (JournalConflict, KeyError, OSError, TypeError, ValueError, sqlite3.Error):
        raise StreamCompletionUnconfirmed("The accepted OpenAI response could not be recorded privately") from None


def stored_response_in(db, turn_id, attempt):
    if not attempt or not attempt.get("stored_response_route") or db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_openai_response_checkpoints'",
    ).fetchone() is None:
        return None
    return db.execute("""
        SELECT digest, checkpoint FROM coding_openai_response_checkpoints WHERE stream=? AND attempt_seq=?
    """, (turn_id, attempt["sequence"])).fetchone()


def _read_checkpoint(turn, attempt):
    with turn.journal.transaction() as db:
        row = stored_response_in(db, turn.id, attempt)
    if row is None:
        return None
    digest, raw = row
    checkpoint = json.loads(raw)
    if contract_digest(checkpoint) != digest:
        raise ValueError("The saved OpenAI checkpoint changed")
    return _verify_checkpoint(attempt, checkpoint), checkpoint


async def recover_stored_response(client, turn, attempt, validator, *, schedule=None):
    from llmcore.exceptions import LLMCoreError, SessionInputChanged
    from llmcore.sessions import SessionInputPin

    if not attempt.get("stored_response_route"):
        return None
    try:
        retained = await asyncio.to_thread(_read_checkpoint, turn, attempt)
        if retained is None:
            return None
        recover = getattr(client, "recover_openai_completion", None)
        if not callable(recover):
            raise UnsettledTurn("contract_changed", "The saved OpenAI response requires llmcore recovery support")
        route, checkpoint = retained
        binding = attempt["completion"]
        return await recover(SessionInputPin(**binding["session"]), binding["key"], target=route.target,
                             checkpoint=checkpoint, validate_tool_proposal=validator,
                             **({"request_schedule": schedule} if schedule is not None else {}))
    except SessionInputChanged:
        raise UnsettledTurn("history_changed", "The accepted OpenAI response no longer matches the saved session") from None
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error, LLMCoreError):
        raise UnsettledTurn("provider_outcome_unknown",
                            "OpenAI accepted the request. Resume to look up the original reply, or archive the turn.") from None
