"""Observe durable participant commands while a local request is active."""

import asyncio
import json
import sqlite3

from wairu.sessions.journal import _is_contention, drain_write


def _control_recorded(host, commands):
    with host.journal.transaction() as db:
        return db.execute("""SELECT 1 FROM events WHERE stream=?
                          AND command IN (SELECT value FROM json_each(?))
                          AND kind IN ('participant.left', 'participant.discussion_stopped') LIMIT 1""",
                          (host.stream, commands)).fetchone() is not None


async def run_participant_work(host, commands, poll_ms, work):
    if poll_ms is None:
        from wairu.config import load_default_config

        poll_ms = load_default_config()["wairu"]["coordination"]["participants"]["discussion_stop_poll_ms"]
    encoded = json.dumps(commands)
    task = asyncio.create_task(work())
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=poll_ms / 1000)
            if done:
                return task.result()
            try:
                if await asyncio.to_thread(_control_recorded, host, encoded):
                    return None
            except sqlite3.OperationalError as exc:
                if not _is_contention(exc):
                    raise
    finally:
        if not task.done():
            task.cancel()
        _, interrupted = await drain_write(asyncio.gather(task, return_exceptions=True))
        if interrupted is not None:
            raise interrupted
