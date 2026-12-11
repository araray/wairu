"""Follow retained stdout and stderr with independent byte cursors."""

import asyncio
import codecs
import sqlite3

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextBufferConfig, TextView, TextWrap

from wairu.host.job_access import job_state, plain_output
from wairu.host.protocol import HostError
from wairu.sessions.live_process_usage import format_live_process_activity
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, JobError
from wairu.sessions.process_usage import format_resource_usage


class JobOutputView(Stack):
    def __init__(self, access, job_id, stream, first, close):
        self.access, self.job_id, self.stream = access, job_id, stream
        self.first = first
        self.close = close
        self.status = Label("Opening output…")
        self.resources = Label("")
        self.body = TextView(
            WidgetConfig("job-output", focusable=True, tab_index=1),
            TextBuffer(TextBufferConfig(max_lines=4096, max_line_bytes=16 * 1024)),
        )
        self.body.set_follow(True)
        self.body.set_selectable(True)
        self.body.set_wrap(TextWrap.CHAR)
        job = first[0]["job"]
        self.label, self.pty = job["label"], job.get("terminal") == "pty"
        self.title = Label(self._heading())
        super().__init__(self.title, self.body, self.status, self.resources, id="job-output-view")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1), Length.cells(0)])
        self._worker = self._router = self._key_handler = None

    def _heading(self):
        output_name = "terminal output" if self.pty and self.stream == "stdout" else self.stream
        shortcuts = "Esc Close" if self.pty else "← stdout · → stderr · Esc Close"
        return f"{self.label} · {output_name} · {shortcuts}"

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
        key = payload.get("key") if isinstance(payload, dict) else None
        if key == "Esc":
            asyncio.get_running_loop().call_soon(self.close)
        elif not self.pty and key in {"Left", "Right"}:
            stream = "stdout" if key == "Left" else "stderr"
            if stream != self.stream:
                self._worker.cancel()
                self.stream, self.first = stream, None
                self.body.set_text("")
                self.body.set_follow(True)
                self.title.set_text(self._heading())
                self.status.set_text("Opening output…")
                self._worker = asyncio.create_task(self._follow())
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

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
                self.set_track(3, Length.cells(0))
                return
            except (OSError, ValueError, sqlite3.Error):
                self.status.set_text(f"Waiting for job output · cursor {offset}")
                self.set_track(3, Length.cells(0))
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
            if resource_usage := row.get("resource_usage"):
                self.resources.set_text(format_resource_usage(resource_usage))
                self.set_track(3, Length.cells(1))
            elif sample := row.get("process_sample"):
                self.resources.set_text(format_live_process_activity(sample))
                self.set_track(3, Length.cells(1))
            else:
                self.set_track(3, Length.cells(0))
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
