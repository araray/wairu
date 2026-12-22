"""Aggregate context measurements from settled recorded provider attempts."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import sqlite3

from wairu.sessions.conversation_index import INTERACTIVE_TURN
from wairu.sessions.journal import default_journal

logger = logging.getLogger(__name__)
_TOKEN_FIELDS = (
    "max_context_length", "final_token_count", "tool_schema_tokens", "reserved_response_tokens", "safety_margin_tokens",
)
_ROUTE_FIELDS = ("provider", "model", "configured_instance")
_TRUNCATION = "context_truncation_applied"


async def read_live_context(client, session_id):
    getter = getattr(client, "get_last_interaction_context_info", None)
    if callable(getter) and session_id:
        try:
            details = getter(session_id)
            return await details if inspect.isawaitable(details) else details
        except Exception as exc:
            logger.debug("Local context measurement unavailable (%s)", type(exc).__name__)
    return None


def _route_value(value):
    return isinstance(value, str) and 0 < len(value) <= 256 and value.isprintable() and bool(value.strip())


def valid_context_observation(observation):
    required = {*_TOKEN_FIELDS, "provider", "model", _TRUNCATION}
    return (
        isinstance(observation, dict)
        and required <= observation.keys() <= required | {"configured_instance"}
        and all(type(observation[key]) is int and 0 <= observation[key] < 2**63 for key in _TOKEN_FIELDS)
        and observation["max_context_length"] > 0
        and all(_route_value(observation[key]) for key in _ROUTE_FIELDS if key in observation)
        and type(observation[_TRUNCATION]) is bool
    )


def context_observation(details, service):
    """Allow only numeric limits, a shortening flag, and the actual serving route."""
    values = {key: getattr(details, key, None) for key in (*_TOKEN_FIELDS, "provider", "model", _TRUNCATION)}
    if service and (service.get("adapter_provider", service.get("provider")), service.get("model")) == (
        values["provider"], values["model"],
    ):
        instance = service.get("configured_instance")
        if _route_value(instance) and instance != values["provider"]:
            values["configured_instance"] = instance
    return values if valid_context_observation(values) else None


def read_saved_context_in(db, workspace, parent, session_id, *, turn_id=None):
    row = db.execute(f"""
        SELECT attempt.at, json_extract(attempt.body,'$.context_observation') AS observation
        FROM streams s
        JOIN events opening ON opening.stream=s.id AND opening.seq=1
        JOIN events attempt ON attempt.stream=s.id AND attempt.kind='attempt.settled'
        WHERE s.workspace=? AND s.parent=? AND {INTERACTIVE_TURN}
          AND json_extract(opening.body,'$.llmcore_session_id')=?
          AND (? IS NULL OR s.id=?)
          AND json_type(attempt.body,'$.context_observation')='object'
          AND NOT EXISTS (
              SELECT 1 FROM events terminal WHERE terminal.stream=s.id AND terminal.kind='turn.archived'
          )
        ORDER BY attempt.rowid DESC LIMIT 1
    """, (workspace, parent, session_id, turn_id, turn_id)).fetchone()
    if row and valid_context_observation(values := json.loads(row["observation"])):
        return values, row["at"]
    return None


def _read_saved_context(workspace, parent, session_id):
    with default_journal().transaction() as db:
        return read_saved_context_in(db, workspace, parent, session_id)


async def read_saved_context(workspace, parent, session_id):
    if parent and session_id:
        try:
            return await asyncio.to_thread(_read_saved_context, workspace, parent, session_id)
        except (OSError, ValueError, sqlite3.Error) as exc:
            logger.debug("Saved context measurement unavailable (%s)", type(exc).__name__)
    return None


async def read_prepared_native_context(workspace, parent, session_id):
    from wairu.sessions.recorded_provider import conversation_provider_attempts, format_native_input

    if parent and session_id:
        try:
            attempts = await asyncio.to_thread(
                conversation_provider_attempts, default_journal(), workspace, parent, limit=1, session_id=session_id,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            logger.debug("Prepared native input unavailable (%s)", type(exc).__name__)
        else:
            if attempts:
                item = attempts[0]
                return (f"{item.route['instance']}:{item.route['model']} · request #{item.request_sequence} · "
                        f"{format_native_input(item.route.get('native_input')) or 'estimate unavailable for this attempt'}")
    return None
