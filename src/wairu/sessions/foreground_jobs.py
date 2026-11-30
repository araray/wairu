"""Keep a foreground shell wait attached to one durable supervisor job."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from contextlib import suppress
from contextvars import ContextVar

from wairu.sessions.local_process import last_output_lines, shell_command_argv
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, PAGE_BYTES, JobError

FOREGROUND_EXIT_STATES = frozenset({"exited", "timed_out"})


class ForegroundCommand:
    def __init__(self, jobs, job_id, turn_id, max_output, *, env, detach_after_seconds=0, pipefail=False, tail_lines=0):
        self.jobs, self.job_id, self.turn_id = jobs, job_id, turn_id
        self.limit = max(0, min(PAGE_BYTES, max_output))
        self.detach_after_seconds = detach_after_seconds
        self.env = env
        self.pipefail = pipefail
        self.tail_lines = tail_lines

    async def launch(self, command, timeout_seconds):
        return await self._launch(
            self.jobs.start, shell_command_argv(command, pipefail=self.pipefail), label="Shell command",
            timeout_seconds=timeout_seconds,
            job_id=self.job_id, foreground_turn=self.turn_id, detach_after_seconds=self.detach_after_seconds,
            env=self.env,
        )

    async def recover(self, command, *, allow_launch, before_launch=None):
        await self._launch(self.jobs.resume_foreground, self.job_id, self.turn_id, command,
                           allow_launch=allow_launch, env=self.env, pipefail=self.pipefail, before_launch=before_launch)

    async def _launch(self, operation, *args, **kwargs):
        worker = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            await asyncio.gather(worker, return_exceptions=True)
            await self.cancel()
            raise

    async def cancel(self):
        with suppress(JobError, OSError, sqlite3.Error):
            await asyncio.to_thread(self.jobs.stop, self.job_id, foreground_turn=self.turn_id)

    def inspect(self):
        return self.jobs.foreground(self.job_id, self.turn_id)

    async def collect(self, observe=None):
        start = time.monotonic()
        last_state, next_sample = None, start
        last_sample_at = None
        while True:
            state = await asyncio.to_thread(self.inspect)
            if observe is not None:
                now = time.monotonic()
                phase = state["attachment"], state["state"]
                sample_at = state.get("process_sample", {}).get("at_ms")
                new_sample = sample_at is not None and sample_at != last_sample_at
                if phase != last_state or new_sample or now >= next_sample:
                    if new_sample:
                        last_sample_at = sample_at
                    else:
                        state.pop("process_sample", None)
                    observe(state, int((now - start) * 1000))
                    last_state, next_sample = phase, now + 1
            if state["attachment"] == "detached":
                reason = state.get("detach_reason")
                return {
                    "status": "detached", "job_id": self.job_id, "returncode": None,
                    **({"detach_reason": reason} if reason else {}),
                    "message": "The command continues under this job ID. Use read_job for output and the final exit status.",
                }
            if state["state"] == "unknown":
                raise JobError("The foreground command lost its supervisor. Its exit status is unknown.")
            if state["state"] not in ACTIVE_JOB_STATES:
                return await asyncio.to_thread(self._terminal_result, state)
            await asyncio.sleep(0.1)

    def _terminal_result(self, state):
        status = state["state"]
        outputs = {stream: self._tail(stream, state[f"{stream}_bytes"]) for stream in ("stdout", "stderr")}
        if status != "exited" and state["detail"]:
            outputs["stderr"] = "\n".join(filter(None, (outputs["stderr"], state["detail"])))
        return {
            "status": status, "job_id": self.job_id, **outputs, "timed_out": status == "timed_out",
            "returncode": state["returncode"] if status == "exited" else -1,
        }

    def _tail(self, stream, total):
        if not total:
            return ""
        if not self.limit:
            return f"[{total} retained-output bytes. Use read_job to inspect them.]"
        offset = max(0, total - self.limit)
        page, data = self.jobs.read(self.job_id, stream, offset, self.limit)
        selected = last_output_lines(data, self.tail_lines, b"\n")
        body = selected.decode("utf-8", errors="replace")
        start = page["offset"] + len(data) - len(selected)
        if start:
            return f"[Showing bytes {start} to {page['next_offset']} of {total}. Use read_job for retained output.]\n{body}"
        return body


foreground_command: ContextVar[ForegroundCommand | None] = ContextVar("foreground_command", default=None)
