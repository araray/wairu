"""Browse a captured transcript prefix while the live attachment keeps following."""

import asyncio

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import AgentTranscript, AgentTranscriptModel, Label, Stack, TranscriptRole

from wairu.host.protocol import TRANSCRIPT_WINDOW_LIMIT


class TranscriptHistoryView(Stack):
    def __init__(self, records, through, read, append, open_text, close, *, conversation):
        self.tail = through
        self.coordinate = "positions" if conversation else "sequences"
        self.read, self.append, self.open_text, self.close = read, append, open_text, close
        self.task = None
        self.title, self.hint = Label(""), Label("")
        self.model = AgentTranscriptModel()
        self.transcript = AgentTranscript(WidgetConfig("transcript-history-body", tab_index=1), model=self.model)
        self.transcript.set_follow(False)
        super().__init__(self.title, self.transcript, self.hint, id="transcript-history")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        self._show(records, through)

    def _show(self, records, through):
        self.through = through
        self.after = max(0, through - TRANSCRIPT_WINDOW_LIMIT)
        interval = f"{self.coordinate} {self.after + 1}–{through} of {self.tail}" if through else "empty"
        self.title.set_text(f"Transcript history · {interval}")
        self.model.clear()
        self.text_blocks = {}
        for row in records:
            block = self.append(self.model, row, historical=True)
            if "text_bytes" in row:
                self.text_blocks[block] = row
        if not records:
            self.model.append_block(TranscriptRole.SYSTEM, "No displayable transcript records in this range.", 0)
        self.transcript.scroll_to_line(0)
        hints = ["Esc Return", "Enter Open text at top"]
        if self.after:
            hints.append("] Older")
        if through < self.tail:
            hints.append("[ Newer")
        self.hint.set_text(" · ".join(hints))

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handlers = [self.router.add_handler(self, kind, self._key, capture=True)
                         for kind in ("input.key.pressed", "input.text")]

    def on_unmount(self):
        if self.task is not None:
            self.task.cancel()
        for handle in self.handlers:
            self.router.remove_handler(handle)
        super().on_unmount()

    def _key(self, context):
        event = context.event
        key = event.payload.get("text" if event.type == "input.text" else "key")
        if key in ("Esc", "Escape"):
            asyncio.get_running_loop().call_soon(self.close)
        elif key == "Enter":
            if self.task is None:
                anchor = self.transcript.viewport_state()["anchor_block"]
                if (row := self.text_blocks.get(anchor)) is None:
                    self.hint.set_text("Scroll a prompt or reply to the top · Enter Open text · Esc Return")
                else:
                    self.task = asyncio.create_task(self._open(row))
        elif key not in ("[", "]"):
            return
        elif self.task is None:
            through = self.after if key == "]" else min(self.tail, self.through + TRANSCRIPT_WINDOW_LIMIT)
            if through and through != self.through:
                self.task = asyncio.create_task(self._page(through))
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    async def _page(self, through):
        try:
            records = await self.read(max(0, through - TRANSCRIPT_WINDOW_LIMIT), through)
        except (OSError, ValueError) as exc:
            self.hint.set_text(f"{exc} · retry page or Esc Return")
        else:
            self._show(records, through)
        finally:
            self.task = None

    async def _open(self, row):
        try:
            await self.open_text(row.get("position", row["seq"]), row)
        except (OSError, ValueError) as exc:
            self.hint.set_text(f"{exc} · Enter Retry · Esc Return")
        finally:
            self.task = None
