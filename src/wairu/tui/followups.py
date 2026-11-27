"""AVUI queue state shared by the live composer and the next-turn runner."""

import asyncio
from dataclasses import replace

from wairu.sessions.followups import (
    MAX_FOLLOWUPS,
    Followup,
    edited_followup,
    move_followup,
    select_followup,
    validate_prompt,
)


class TerminalFollowups:
    def __init__(self, store):
        self.store = store
        self.entries: list[Followup] = []
        self._live_images = {}
        self._admitted = None
        self._lock = asyncio.Lock()

    @property
    def ready(self):
        return self.entries[0] if self.entries and self.entries[0].state == "queued" else None

    def _refresh(self, entries):
        self.entries = [entry for entry in entries if entry.turn_id != self._admitted]

    def admitted(self, turn_id):
        self._admitted = turn_id
        self._refresh(self.entries)

    async def add(self, turn_id, text, images=()):
        validate_prompt(text)
        async with self._lock:
            if self.store is not None:
                self._refresh(await asyncio.to_thread(self.store.add, turn_id, text, images))
            elif len(self.entries) >= MAX_FOLLOWUPS:
                raise ValueError(f"The queue holds at most {MAX_FOLLOWUPS} follow-ups")
            else:
                state = self.entries[0].state if self.entries else "queued"
                self.entries.append(Followup(turn_id, text, state, len(images)))
                if images:
                    self._live_images[turn_id] = tuple(images)

    async def edit(self, selected, text):
        async with self._lock:
            if self.store is not None:
                self._refresh(await asyncio.to_thread(self.store.edit, selected, text))
            else:
                current = edited_followup(self.entries, selected, text)
                self.entries[self.entries.index(current)] = replace(current, text=text)

    async def update(self, action, identifier="", value=None):
        if action == "edit":
            await self.edit(identifier, value)
            return
        async with self._lock:
            if self.store is not None:
                self._refresh(await asyncio.to_thread(self.store.update, action, identifier, value))
            elif action == "remove":
                entry = select_followup(self.entries, identifier)
                self.entries.remove(entry)
                self._live_images.pop(entry.turn_id, None)
            elif action == "move":
                self.entries = move_followup(self.entries, identifier, value)
            elif action in ("pause", "resume"):
                state = "paused" if action == "pause" else "queued"
                self.entries = [replace(entry, state=state) for entry in self.entries]

    async def take(self, selected):
        async with self._lock:
            if self.ready != selected:
                return False
            self.entries.pop(0)
            self._live_images.pop(selected.turn_id, None)
            return True

    def live_images(self, selected):
        return self._live_images.get(selected.turn_id, ())
