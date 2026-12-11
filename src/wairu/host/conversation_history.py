"""Use the recorded conversation projection locally or through a scoped host."""

import asyncio
from pathlib import Path

from wairu.host.client import attach_host
from wairu.sessions.journal import default_journal
from wairu.sessions.session_history import browse_sessions, show_session


class ConversationHistory:
    def __init__(self, workspace, *, journal=None, socket_path=None):
        self.workspace = str(Path(workspace).resolve())
        self.socket_path = socket_path
        self.journal = default_journal() if journal is None and socket_path is None else journal

    async def browse(self, **options):
        if self.socket_path is None:
            return await asyncio.to_thread(browse_sessions, self.journal, self.workspace, **options)
        async with attach_host(self.socket_path, workspace=self.workspace) as client:
            return await client.browse_conversations(**options)

    async def show(self, session_id, **options):
        if self.socket_path is None:
            return await asyncio.to_thread(show_session, self.journal, self.workspace, session_id, **options)
        async with attach_host(self.socket_path, workspace=self.workspace) as client:
            return await client.read_conversation_history(session_id, **options)
