"""Follow one retained process stream with an independent byte cursor."""

import asyncio
import codecs
import sqlite3

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextBufferConfig, TextView, TextWrap

from wairu.host.job_access import job_state, plain_output
from wairu.host.protocol import HostError
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, JobError


class JobOutputView(Stack):
    def __init__(self, access, job_id, stream, first, close):
        self.access, self.job_id, self.stream = access, job_id, stream
        self.first = first
        self.close = close
        self.status = Label("Opening output…")
        self.body = TextView(
            WidgetConfig("job-output", focusable=True, tab_index=1),
            TextBuffer(TextBufferConfig(max_lines=4096, max_line_bytes=16 * 1024)),
        )
        self.body.set_follow(True)
        self.body.set_selectable(True)
        self.body.set_wrap(TextWrap.CHAR)
        job = first[0]["job"]
        output_name = "terminal output" if job.get("terminal") == "pty" and stream == "stdout" else stream
        self.title = Label(f"{job['label']} · {output_name} · Esc Close")
        super().__init__(self.title, self.body, self.status, id="job-output-view")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        self._worker = self._router = self._key_handler = None

    def on_mount(self):
        super().on_mount()
        self._router = self.tree.router
        self._key_handler = self._router.add_handler(self, "input.key.pressed", self._key, capture=True)
        self._worker = asyncio.create_task(self._follow())

    def on_unmount(self):
        if self._worker is not None:
            self._worker.cancel()
        if self._key_handler is not None:
            self._router.remove_handler(self._key_handler)
        super().on_unmount()

    def _key(self, context):
        payload = context.event.payload
        if isinstance(payload, dict) and payload.get("key") == "Esc":
            context.mark_handled()
            asyncio.get_running_loop().call_soon(self.close)

    async def shutdown(self):
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)

    async def _follow(self):
        offset = 0
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending, self.first = self.first, None
        while True:
            try:
                if pending is None:
                    page, data = await self.access.read(self.job_id, self.stream, offset)
                else:
                    page, data = pending
                    pending = None
            except (JobError, HostError) as exc:
                self.status.set_text(str(exc))
                return
            except (OSError, ValueError, sqlite3.Error):
                self.status.set_text(f"Waiting for job output · cursor {offset}")
                await asyncio.sleep(0.5)
                continue
            if gap := page["gap"]:
                tail = plain_output(decoder.decode(b"", final=True))
                self.body.append_bytes(f"{tail}\n[Bytes {gap[0]} to {gap[1]} evicted]\n")
                decoder.reset()
            offset = page["next_offset"]
            row = page["job"]
            final = page.get("eof", offset == page["total_bytes"] and row["state"] not in ACTIVE_JOB_STATES)
            if text := plain_output(decoder.decode(data, final=final)):
                self.body.append_bytes(text)
            dropped = f" · {page['dropped_bytes']} bytes omitted" if page.get("dropped_bytes") else ""
            self.status.set_text(f"{job_state(row)} · byte {offset} of {page['total_bytes']}{dropped}")
            if final:
                self.body.finish_stream()
                return
            await asyncio.sleep(0 if offset < page["total_bytes"] else 0.2)


async def open_job_output(access, args, close):
    if len(args) not in (1, 2):
        raise ValueError("Use /jobs follow ID [stdout|stderr]")
    job_id = args[0]
    stream = args[1] if len(args) == 2 else "stdout"
    page = await access.read(job_id, stream, 0)
    return JobOutputView(access, job_id, stream, page, close)
