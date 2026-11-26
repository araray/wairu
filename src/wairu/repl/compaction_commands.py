"""Terminal commands for committed compaction revisions."""

import asyncio
import re
from pathlib import Path

from wairu.sessions.compaction_history import inspect_compactions, restore_compaction
from wairu.sessions.journal import default_journal

COMPACTION_ACTIONS = frozenset({"history", "show", "restore"})


def _sequence(text):
    if re.fullmatch(r"[1-9][0-9]{0,18}", text) and (sequence := int(text)) <= 2**63 - 1:
        return sequence
    raise ValueError("Choose a positive handoff sequence from /compact history")


async def compaction_command(session, args):
    action, *fields = args.split()
    action = action.casefold()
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
    parent, session_id = getattr(session, "session_id", None), getattr(session, "llmcore_session_id", None)
    if not parent or not session_id:
        raise ValueError("Open a conversation with a saved Lite session")
    scope = (default_journal(), str(Path.cwd().resolve()), parent, session_id)
    if action == "restore":
        client = getattr(session, "_llmcore", None)
        if client is None or session.active_engine != "lite":
            raise ValueError("Restoring a handoff requires an open Lite conversation with a session store")
        return await restore_compaction(client, *scope, sequence)
    return await asyncio.to_thread(inspect_compactions, *scope, show=action == "show", sequence=sequence, before=before)
