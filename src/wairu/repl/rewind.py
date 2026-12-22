"""Select a settled turn of the current conversation and reopen a fresh branch."""

from __future__ import annotations

import asyncio
import shlex
from pathlib import Path

from wairu.host.job_access import plain_output
from wairu.sessions.journal import default_journal
from wairu.sessions.session_forks import fork_conversation
from wairu.sessions.session_history import UnknownRecordedSession, select_session, show_session

REWIND_USAGE = "Usage: /rewind [TURN] [--name NAME]"
REWIND_EFFECTS = "Files and tool effects stay as they are. The original conversation stays saved."
PAGE_SIZE = 8


def parse_rewind(args):
    fields = shlex.split(args)
    name = None
    if len(fields) >= 2 and fields[-2] == "--name":
        name = fields.pop()
        fields.pop()
    if len(fields) > 1 or (fields and fields[0].startswith("-")):
        raise ValueError(REWIND_USAGE)
    return (fields[0] if fields else None), name


def turn_label(row):
    prompt = " ".join(plain_output(row["prompt"] or "").split())
    engine = "Darwin" if row.get("engine") == "darwin" else "Lite"
    return f"{row['turn_id'][:8]} · {engine} · {prompt[:100] or '(empty prompt)'}"


def turn_preview(row):
    prompt, answer = (plain_output(row[field] or "") for field in ("prompt", "response"))
    if row["prompt_chars"] and row["prompt_chars"] > len(row["prompt"]):
        prompt += "\n…"
    if row["response_chars"] and row["response_chars"] > len(row["response"]):
        answer += "\n…"
    return f"Turn {row['turn_id']}\n\nYou\n{prompt}\n\nWairu\n{answer}"


class ConversationRewind:
    def __init__(self, session, name=None):
        recorded_darwin = session.active_engine == "darwin" and session.darwin_recording_enabled
        if not session._record_coding_turns and not recorded_darwin:
            raise ValueError("Rewind requires a recorded conversation")
        session.check_conversation_switch()
        self.session = session
        self.parent = session.session_id
        self.name = name
        self.journal = default_journal()
        self.workspace = str(Path.cwd().resolve())

    async def page(self, cursor=None):
        try:
            page = await asyncio.to_thread(show_session, self.journal, self.workspace, self.parent,
                                           cursor=cursor, limit=PAGE_SIZE)
        except UnknownRecordedSession:
            raise ValueError("No settled turns to rewind in this conversation") from None
        if not page["turns"]:
            raise ValueError("No settled turns to rewind in this conversation")
        return page

    async def open(self, turn, request_id):
        from llmcore.exceptions import LLMCoreError

        if self.session.session_id != self.parent:
            raise ValueError("This conversation changed. Open /rewind again.")
        self.session.check_conversation_switch()
        client = self.session._llmcore
        if client is None:
            raise ValueError("Choose a model to reopen the verified history in its session store")
        budget, pool = self.session._recorded_budget, self.session.recorded_pool_name
        guard = {"budget": budget, "pool": pool} if budget or pool else None
        if guard is not None and self.session.active_engine == "darwin":
            guard["engine"] = "darwin"
        try:
            result = await fork_conversation(
                client, self.journal, self.workspace, turn, self.name, source_parent=self.parent, rewind_id=request_id,
                rewind_guard=guard,
            )
        except LLMCoreError:
            raise ValueError("Could not read or save the branch in the configured session store") from None
        selection = await asyncio.to_thread(select_session, self.journal, self.workspace, result["session_id"])
        if selection.turn_id is not None:
            raise ValueError("This branch already has its own turns. Open /rewind again.")
        self.session.check_conversation_switch()
        await self.session.start_fresh_conversation(target_session=selection.session_id)
        return selection
