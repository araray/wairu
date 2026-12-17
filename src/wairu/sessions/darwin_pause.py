"""Deliver a companion's durable pause to the owning Darwin task."""

import asyncio
import logging
import math
import sqlite3

from wairu.sessions.journal import _is_contention
from wairu.sessions.turn_pausing import SHARED_DARWIN_PAUSE, advance_darwin_pause, pending_pause

LOG = logging.getLogger(__name__)
DEFAULT_DARWIN_PAUSE_POLL_SECONDS = 0.15


def headless_pause_policy(config):
    enabled = config.get("headless_shared_pause", True)
    if type(enabled) is not bool:
        raise ValueError("[wairu.darwin].headless_shared_pause must be a boolean.")
    if not enabled:
        return {}
    poll = config.get("headless_pause_poll_seconds", DEFAULT_DARWIN_PAUSE_POLL_SECONDS)
    if type(poll) not in (int, float) or not 0 < poll < math.inf:
        raise ValueError("[wairu.darwin].headless_pause_poll_seconds must be positive and finite.")
    return {SHARED_DARWIN_PAUSE: True, "pause_poll_seconds": poll}


class DarwinPauseMonitor:
    def __init__(self, writer, interval):
        self.writer = writer
        self.interval = interval
        self.owner = asyncio.current_task()
        self.interrupt_pending = False
        self.task = asyncio.create_task(self._watch())

    async def _watch(self):
        while True:
            try:
                receipt = await asyncio.to_thread(pending_pause, self.writer)
            except sqlite3.OperationalError as exc:
                if not _is_contention(exc):
                    raise
            else:
                if receipt is not None and receipt["state"] == "queued":
                    if not self.owner.done() and not self.owner.cancelling():
                        self.interrupt_pending = True
                        self.owner.cancel()
                    return
            await asyncio.sleep(self.interval)

    def claim_interrupt(self):
        if self.interrupt_pending and self.owner.cancelling() == 1:
            self.interrupt_pending = False
            self.owner.uncancel()
            return True
        return False

    async def close(self):
        self.task.cancel()
        [result] = await asyncio.gather(self.task, return_exceptions=True)
        if isinstance(result, Exception):
            LOG.debug("Could not observe the Darwin pause for %s: %s", self.writer.id, result)


async def move_darwin_pause(recording, *, resume=False):
    writer = recording.writer
    receipt = await asyncio.to_thread(advance_darwin_pause, writer.journal, writer.workspace, writer.id, resume=resume)
    if receipt:
        await asyncio.to_thread(recording.load)
    return receipt


async def settle_darwin_pause(recording, trace=None):
    if not recording.opening.get(SHARED_DARWIN_PAUSE):
        return None
    receipt = await asyncio.to_thread(pending_pause, recording.writer)
    if receipt is None or receipt["state"] not in ("queued", "paused"):
        return None
    receipt = await move_darwin_pause(recording)
    if receipt and receipt["state"] == "paused":
        if trace is not None:
            trace.darwin_stop("operator_pause")
        return receipt
    return None
