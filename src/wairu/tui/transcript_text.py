"""Page through the verified visible bytes of one committed transcript entry."""

import asyncio

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextBufferConfig, TextView, TextWrap

from wairu.host.artifact_access import visible_artifact_text

TEXT_PAGE_BYTES = 8 * 1024
_UTF8_OVERLAP = 3
TEXT_PAGE_REQUEST = TEXT_PAGE_BYTES + _UTF8_OVERLAP


def text_page(data, offset):
    """Assign a split UTF-8 character to the page where its first byte occurs."""
    start = 0
    if offset:
        while start < min(len(data), _UTF8_OVERLAP) and data[start] & 0xC0 == 0x80:
            start += 1
    end = min(len(data), TEXT_PAGE_BYTES)
    while end < len(data) and data[end] & 0xC0 == 0x80:
        end += 1
    return visible_artifact_text(data[start:end].decode("utf-8")), offset + start, offset + end


class TranscriptTextView(Stack):
    def __init__(self, page, data, title, read, close):
        self.origin, self.read, self.close = page, read, close
        self.task = None
        self.heading, self.hint = Label(title), Label("")
        self.body = TextView(
            WidgetConfig("transcript-text-body", focusable=True, tab_index=1),
            TextBuffer(TextBufferConfig(max_lines=TEXT_PAGE_BYTES + 4, max_line_bytes=4 * (TEXT_PAGE_BYTES + 3))),
        )
        self.body.set_wrap(TextWrap.CHAR)
        self.body.set_selectable(True)
        super().__init__(self.heading, self.body, self.hint, id="transcript-text-view")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        self._show(page, data)

    def _show(self, page, data):
        text, start, end = text_page(data, page["offset"])
        self.body.set_text(text if text else "[Empty transcript entry]")
        self.body.scroll_to_line(0)
        self.offset = page["offset"]
        total = page["text_bytes"]
        self.next_offset = self.offset + TEXT_PAGE_BYTES if end < total else None
        hints = [f"Bytes {start + 1}–{end} of {total}" if total else "0 bytes", "Esc Return"]
        if self.offset:
            hints.append("[ Previous")
        if self.next_offset is not None:
            hints.append("] Next")
        self.hint.set_text(" · ".join(hints))

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handlers = tuple(self.router.add_handler(self, kind, self._key, capture=True)
                              for kind in ("input.key.pressed", "input.text"))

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
        elif key not in ("[", "]"):
            return
        elif self.task is None:
            offset = self.offset - TEXT_PAGE_BYTES if key == "[" else self.next_offset
            if offset is not None and offset >= 0:
                self.task = asyncio.create_task(self._read(offset))
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    async def _read(self, offset):
        try:
            page, data = await self.read(offset, self.origin)
            self._show(page, data)
        except (OSError, ValueError) as exc:
            self.hint.set_text(f"{exc} · retry page or Esc Return")
        finally:
            self.task = None
