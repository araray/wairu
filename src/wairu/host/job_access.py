"""Use the same job commands and completion cursor in local and attached clients."""

import asyncio

from rich.text import Text

from wairu.host.protocol import HostError
from wairu.sessions.process_jobs import JobCursorError


class LocalJobAccess:
    def __init__(self, store):
        self.store = store

    async def list(self):
        return await asyncio.to_thread(self.store.list)

    async def read(self, job, stream, offset, limit=4096):
        return await asyncio.to_thread(self.store.read, job, stream, offset, limit)

    async def stop(self, job):
        return await asyncio.to_thread(self.store.stop, job)

    async def completions(self, after):
        return await asyncio.to_thread(self.store.completions, after)


class HostJobAccess:
    def __init__(self, connection, anchor, *, conversation):
        self.connection = connection
        self.anchor = anchor
        self.conversation = conversation

    async def list(self):
        return await self.connection("job.list").list_jobs(self.anchor, conversation=self.conversation)

    async def read(self, job, stream, offset, limit=4096):
        return await self.connection("job.read").read_job(
            self.anchor, job, conversation=self.conversation, stream=stream, offset=offset, limit=limit,
        )

    async def stop(self, job):
        return await self.connection("job.stop").stop_job(self.anchor, job, conversation=self.conversation)

    async def completions(self, after):
        return await self.connection("job.completions").job_completions(
            self.anchor, conversation=self.conversation, after=after,
        )


class JobNotices:
    """Advance only after the client has displayed each committed completion."""

    def __init__(self):
        self.cursor = None

    async def poll(self, access, display):
        try:
            page = await access.completions(self.cursor)
        except (HostError, JobCursorError) as exc:
            if isinstance(exc, HostError) and exc.error["code"] != "cursor_ahead":
                raise
            self.cursor = (await access.completions(None))["next_after"]
            await display(None)
            return
        for row in page["records"]:
            if await display(row) is False:
                return
            self.cursor = row["sequence"]
        self.cursor = page["next_after"]


def job_state(row):
    state = row["state"].replace("_", " ")
    return f"{state} · exit {row['returncode']}" if row["returncode"] is not None else state


def job_notice(row):
    if row is None:
        return "Job completion history changed. Use /jobs to see the available results."
    return f"Job {job_state(row)} · {row['label']} · {row['id']}"


def plain_output(text):
    text = Text.from_ansi(text).plain
    return "".join(char for char in text if char.isprintable() or char in "\n\t")


async def run_job_command(access, args):
    if not args:
        rows = await access.list()
        return "\n".join(f"{row['id']}  {job_state(row)}  {row['label']}" for row in rows
                         ) or "No background jobs in this conversation."
    if len(args) == 2 and args[0] == "stop":
        row = await access.stop(args[1])
        return f"{row['id']}  {job_state(row)}  {row['label']}"
    if 2 <= len(args) <= 4 and args[0] == "read":
        stream = args[2] if len(args) >= 3 else "stdout"
        offset = int(args[3]) if len(args) == 4 else 0
        page, data = await access.read(args[1], stream, offset)
        header = f"{job_state(page['job'])} · {stream} bytes {page['offset']} to {page['next_offset']} of {page['total_bytes']}"
        if gap := page["gap"]:
            header += f" · bytes {gap[0]} to {gap[1]} evicted"
        return f"{header}\n{plain_output(data.decode('utf-8', errors='replace'))}"
    raise ValueError("Use /jobs, /jobs read ID [stdout|stderr] [OFFSET] or /jobs stop ID.")
