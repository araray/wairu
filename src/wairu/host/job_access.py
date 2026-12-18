"""Use the same job commands and completion cursor in local and attached clients."""

import asyncio
import os
import sys
from contextlib import nullcontext

from rich.text import Text

from wairu.host.protocol import HostError
from wairu.sessions.process_jobs import JobCursorError


class LocalJobAccess:
    def __init__(self, store):
        self.store = store

    async def start_shell(self, command, config):
        terminal = not command.strip()
        if terminal and (os.name != "posix" or not (sys.stdin.isatty() and sys.stdout.isatty())):
            raise ValueError("Open /shell from a local POSIX terminal, or use /shell COMMAND.")
        plugins = (config or {}).get("wairu", {}).get("plugins", {})
        shell = plugins.get("shell", {})
        blocked = shell.get("blocked_commands", ("rm -rf /", ":(){ :|:& };:"))
        jobs = plugins.get("jobs", {})
        startup = {"startup_timeout_seconds": jobs["startup_timeout_seconds"]} if "startup_timeout_seconds" in jobs else {}
        if terminal:
            return await asyncio.to_thread(
                self.store.start, [os.environ.get("SHELL") or "/bin/sh", "-i"],
                label="Interactive shell", blocked=blocked, terminal=True, **startup,
            )
        return await asyncio.to_thread(self.store.start_shell, command, label="Operator shell", blocked=blocked, **startup)

    async def list(self):
        return await asyncio.to_thread(self.store.list, include_sample=True)

    async def read(self, job, stream, offset, limit=4096):
        return await asyncio.to_thread(self.store.read, job, stream, offset, limit, include_sample=True)

    async def stop(self, job):
        return await asyncio.to_thread(self.store.stop, job)

    async def detach(self, job):
        return await asyncio.to_thread(self.store.detach, job)

    async def completions(self, after):
        return await asyncio.to_thread(self.store.completions, after)

    async def review_completions(self, after):
        return await asyncio.to_thread(self.store.review_completions, after)


class HostJobAccess:
    def __init__(self, connection, anchor, *, conversation, output_connection=None):
        self.connection = connection
        self.output_connection = output_connection
        self.anchor = anchor
        self.conversation = conversation

    async def list(self):
        return await self.connection("job.list").list_jobs(self.anchor, conversation=self.conversation)

    async def read(self, job, stream, offset, limit=4096):
        scope = self.output_connection() if self.output_connection is not None else nullcontext()
        async with scope:
            return await self.connection("job.read").read_job(
                self.anchor, job, conversation=self.conversation, stream=stream, offset=offset, limit=limit,
            )

    async def stop(self, job):
        return await self.connection("job.stop").stop_job(self.anchor, job, conversation=self.conversation)

    async def detach(self, job):
        return await self.connection("job.detach").detach_job(self.anchor, job, conversation=self.conversation)

    async def completions(self, after):
        return await self.connection("job.completions").job_completions(
            self.anchor, conversation=self.conversation, after=after,
        )

    async def review_completions(self, after):
        return await self.connection("job.review-completions").review_completions(
            self.anchor, conversation=self.conversation, after=after,
        )


class JobNotices:
    """Advance only after the client has displayed each committed completion."""

    def __init__(self, *, reviewers=False):
        self.cursor = None
        self.reviewers = reviewers

    def _page(self, access, after):
        return (access.review_completions if self.reviewers else access.completions)(after)

    async def prime(self, access):
        self.cursor = (await self._page(access, None))["next_after"]

    async def poll(self, access, display):
        try:
            page = await self._page(access, self.cursor)
        except (HostError, JobCursorError) as exc:
            if isinstance(exc, HostError) and exc.error["code"] != "cursor_ahead":
                raise
            await self.prime(access)
            await display(None)
            return
        for row in page["records"]:
            if row.get("attachment") != "foreground" and await display(row) is False:
                return
            self.cursor = row["sequence"]
        self.cursor = page["next_after"]


def job_state(row):
    state = row["state"].replace("_", " ")
    if row.get("attachment") and row.get("finished") is None:
        state = f"{state} · {row['attachment']}"
    return f"{state} · exit {row['returncode']}" if row["returncode"] is not None else state


def job_notice(row):
    if row is None:
        return "Job completion history changed. Use /jobs to see the available results."
    if notice := swarm_job_notice(row):
        return notice
    return f"Job {job_state(row)} · {row['label']} · {row['id']}"


def swarm_job_notice(row):
    if batch := row.get("swarm_batch"):
        code = row["returncode"]
        if code in (0, 1):
            outcome = "finished" if code == 0 else "incomplete"
            return f"Swarm review job {outcome} · /swarm status {batch}"
        return f"Swarm review job interrupted · /tasks · {batch}"
    return None


def review_notice(row):
    from wairu.sessions.swarm_job_notices import review_result_command

    if row is None:
        return "Reviewer completion history changed. Use /swarm status to inspect the batch."
    state = row["state"].replace("_", " ")
    return f"Reviewer {row['member']} {state} · {review_result_command(row)}"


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
    if len(args) == 2 and args[0] == "detach":
        row = await access.detach(args[1])
        if row["attachment"] == "detached":
            return f"Detached shell job {row['id']}. Use /jobs read {row['id']} for output."
        return f"Shell job {row['id']} is {job_state(row)}."
    if 2 <= len(args) <= 4 and args[0] == "read":
        stream = args[2] if len(args) >= 3 else "stdout"
        offset = int(args[3]) if len(args) == 4 else 0
        page, data = await access.read(args[1], stream, offset)
        header = f"{job_state(page['job'])} · {stream} bytes {page['offset']} to {page['next_offset']} of {page['total_bytes']}"
        if gap := page["gap"]:
            header += f" · bytes {gap[0]} to {gap[1]} evicted"
        return f"{header}\n{plain_output(data.decode('utf-8', errors='replace'))}"
    raise ValueError("Use /jobs, /jobs read ID [stdout|stderr] [OFFSET], /jobs stop ID or /jobs detach ID.")
