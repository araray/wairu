"""AVUI queue state shared by the live composer and the next-turn runner."""

import asyncio
from dataclasses import replace

from wairu.sessions.followups import (
    MAX_FOLLOWUPS,
    Followup,
    FollowupSnapshot,
    edited_followup,
    move_followup,
    select_followup,
    validate_followup_prompt,
)
from wairu.sessions.journal import drain_write


class TerminalFollowups:
    def __init__(self, store):
        self.store = store
        self.entries: list[Followup] = []
        self.opening_image: Followup | None = None
        self._live_images = {}
        self._admitted = None
        self._held = False
        self._lock = asyncio.Lock()

    @property
    def ready(self):
        return self.entries[0] if self.entries and self.entries[0].state == "queued" else None

    def _refresh(self, entries):
        self.entries = [entry for entry in entries if entry.turn_id != self._admitted]

    def admitted(self, turn_id):
        self._admitted = turn_id
        self._refresh(self.entries)

    async def select_store(self, store):
        async with self._lock:
            if self.store is None and store is not None:
                if self.opening_image is not None:
                    return
                snapshot = FollowupSnapshot(tuple(self.entries), self._held)
                if snapshot.entries or snapshot.held:
                    entries, cancelled = await drain_write(asyncio.to_thread(store.adopt_live, snapshot, self._live_images))
                else:
                    entries, cancelled = await asyncio.to_thread(store.entries), None
                self.store = store
                self._refresh(entries)
                self._live_images.clear()
                self._held = False
                if cancelled is not None:
                    raise cancelled
            elif store is None and not self.entries:
                self.store = None

    async def add(self, turn_id, text, images=()):
        validate_followup_prompt(text)
        async with self._lock:
            if self.store is not None:
                self._refresh(await asyncio.to_thread(self.store.add, turn_id, text, images))
            elif len(self.entries) + (self.opening_image is not None) >= MAX_FOLLOWUPS:
                raise ValueError(f"The queue holds at most {MAX_FOLLOWUPS} follow-ups")
            else:
                state = self.entries[0].state if self.entries else ("paused" if self._held else "queued")
                self.entries.append(Followup(turn_id, text, state, len(images)))
                if images:
                    self._live_images[turn_id] = tuple(images)

    async def edit(self, selected, text):
        async with self._lock:
            if self.store is not None:
                saved = await asyncio.to_thread(self.store.edit_snapshot, selected, text)
                self._refresh(saved.entries)
                return replace(saved, entries=tuple(self.entries))
            else:
                current = edited_followup(self.entries, selected, text)
                self.entries[self.entries.index(current)] = replace(current, text=text)
                return FollowupSnapshot(tuple(self.entries), self._held)

    async def snapshot(self):
        async with self._lock:
            if self.store is None:
                return FollowupSnapshot(tuple(self.entries), self._held)
            saved = await asyncio.to_thread(self.store.snapshot)
            self._refresh(saved.entries)
            return FollowupSnapshot(tuple(self.entries), saved.held)

    async def update(self, action, identifier="", value=None, *, hold=True, expected=None):
        if action == "edit":
            await self.edit(identifier, value)
            return
        async with self._lock:
            if self.store is not None:
                options = {"expected": expected} if expected is not None else {}
                self._refresh(await asyncio.to_thread(self.store.update, action, identifier, value, hold=hold, **options))
                return
            if expected is not None:
                FollowupSnapshot(tuple(self.entries), self._held).require(expected)
            if action == "remove":
                entry = select_followup(self.entries, identifier)
                self.entries.remove(entry)
                self._live_images.pop(entry.turn_id, None)
            elif action == "move":
                self.entries = move_followup(self.entries, identifier, value)
            elif action in ("pause", "resume"):
                if hold or action == "resume":
                    self._held = action == "pause"
                state = "paused" if action == "pause" else "queued"
                self.entries = [replace(entry, state=state) for entry in self.entries]

    async def held(self):
        return await asyncio.to_thread(self.store.held) if self.store is not None else self._held

    async def take(self, selected, *, reserve_image=False):
        async with self._lock:
            if self.ready != selected:
                return False
            self.entries.pop(0)
            if reserve_image:
                self.opening_image = selected
            else:
                self._live_images.pop(selected.turn_id, None)
            return True

    def settle_image(self, *, admitted):
        selected, self.opening_image = self.opening_image, None
        if selected is None:
            return
        if admitted:
            self._live_images.pop(selected.turn_id, None)
        else:
            self.entries = [replace(entry, state="paused") for entry in (selected, *self.entries)]

    def live_images(self, selected):
        return self._live_images.get(selected.turn_id, ())
