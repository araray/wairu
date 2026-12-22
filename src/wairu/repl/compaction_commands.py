"""Terminal commands for committed compaction revisions."""

import argparse
import asyncio
import re
from pathlib import Path

from wairu.sessions.compaction_history import audit_compactions, inspect_compactions, restore_compaction
from wairu.sessions.journal import default_journal

COMPACTION_ACTIONS = frozenset({"audit", "history", "show", "restore"})


def supports_lite_compaction(session):
    return getattr(session, "active_engine", None) == "lite" or getattr(session, "recorded_auto", False) is True


def _sequence(text):
    if re.fullmatch(r"[1-9][0-9]{0,18}", text) and (sequence := int(text)) <= 2**63 - 1:
        return sequence
    raise ValueError("Choose a positive handoff sequence from /compact history")


async def compaction_command(session, args):
    action, *fields = args.split()
    action = action.casefold()
    parent, session_id = getattr(session, "session_id", None), getattr(session, "llmcore_session_id", None)
    if not parent or not session_id:
        raise ValueError("Open a conversation with a saved Lite session")
    scope = (default_journal(), str(Path.cwd().resolve()), parent, session_id)
    if action == "audit":
        parser = argparse.ArgumentParser(prog="/compact audit", add_help=False, allow_abbrev=False, exit_on_error=False)
        parser.add_argument("sequence", nargs="?", type=_sequence)
        parser.add_argument("--against", type=_sequence)
        parser.add_argument("--from", dest="start", type=int, default=1)
        parser.add_argument("--limit", type=int, default=12)
        parser.add_argument("--text", dest="show_text", action="store_true")
        try:
            options, extra = parser.parse_known_args(fields)
        except argparse.ArgumentError as exc:
            raise ValueError(str(exc)) from exc
        if extra:
            raise ValueError("Use /compact audit [SEQUENCE] [--against SEQUENCE] [--from N] [--limit 1–50] [--text]")
        client = getattr(session, "_llmcore", None)
        if client is None or not supports_lite_compaction(session):
            raise ValueError("Auditing a handoff requires the original Lite session store")
        return await audit_compactions(client, *scope, **vars(options))
    before = sequence = None
    if action == "history" and fields:
        if len(fields) != 2 or fields[0] != "--before":
            raise ValueError("Use /compact history [--before SEQUENCE]")
        before = _sequence(fields[1])
    elif action == "show" and fields:
        if len(fields) != 1:
            raise ValueError("Use /compact show [SEQUENCE]")
        sequence = _sequence(fields[0])
    elif action == "restore":
        if len(fields) != 1:
            raise ValueError("Use /compact restore SEQUENCE")
        sequence = _sequence(fields[0])
    if action == "restore":
        client = getattr(session, "_llmcore", None)
        if client is None or not supports_lite_compaction(session):
            raise ValueError("Restoring a handoff requires Lite or recorded Auto with the original session store")
        return await restore_compaction(client, *scope, sequence)
    return await asyncio.to_thread(inspect_compactions, *scope, show=action == "show", sequence=sequence, before=before)
