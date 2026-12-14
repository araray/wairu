"""Detached local supervisor that owns the command's process tree."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from contextlib import suppress
from pathlib import Path

from wairu.sessions.journal import CoordinatorBusy, contract_digest
from wairu.sessions.local_process import run_local_command, shell_output_sink
from wairu.sessions.process_jobs import RETAIN_BYTES, JobError, ProcessJobs
from wairu.sessions.process_usage import encode_resource_usage
from wairu.sessions.required_edits import observe_verifier_edit_plan


class _RetainedOutput:
    def __init__(self, jobs, job_id, connection):
        self.jobs = jobs
        self.job_id = job_id
        self.connection = connection
        self.buffers = {1: bytearray(), 2: bytearray()}
        self.failed = False

    def append(self, descriptor, data):
        self.buffers[descriptor].extend(data)
        if len(self.buffers[descriptor]) >= RETAIN_BYTES:
            self.flush()

    def flush(self):
        if not any(self.buffers.values()):
            return
        try:
            if not self.failed:
                self.jobs.output(self.connection, self.job_id, self.buffers)
        except (OSError, sqlite3.Error):
            self.failed = True
        finally:
            for buffer in self.buffers.values():
                buffer.clear()

    def publish(self, truncated):
        self.flush()
        return {}


def _waited_child_usage():
    """Read Linux accounting from the supervisor dedicated to this one command."""
    if sys.platform != "linux":
        return None
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    except (ImportError, OSError):
        return None
    return encode_resource_usage(usage)


async def supervise(jobs, job_id, row, output_connection):
    output = _RetainedOutput(jobs, job_id, output_connection)
    try:
        cwd = await asyncio.to_thread(Path(row["cwd"]).resolve, strict=True)
        if str(cwd) != row["cwd"] or not cwd.is_relative_to(row["workspace"]) or not await asyncio.to_thread(cwd.is_dir):
            raise JobError("The approved working directory changed before execution.")
    except (JobError, OSError, RuntimeError):
        jobs.finish(job_id, "failed", detail="The approved working directory is unavailable.")
        return
    detach_after = row["detach_after_seconds"]
    loop = asyncio.get_running_loop()
    started_at = None
    pending_process_sample = None

    def arm_detach():
        nonlocal started_at
        started_at = loop.time()

    def observe_process_sample(sample):
        nonlocal pending_process_sample
        pending_process_sample = sample

    command = json.loads(row["argv"])
    shell_executable = None
    if isinstance(command, dict):
        # Preserve cmd.exe's raw command text instead of passing it through
        # Windows argv quoting, which changes nested quotes and metacharacters.
        shell_executable, _, command = command["windows_shell"]
    edit_plan = None
    if row["verifier_edit_plan"] is not None:
        try:
            edit_plan = json.loads(row["verifier_edit_plan"])
            before_edits = await asyncio.to_thread(observe_verifier_edit_plan, cwd, edit_plan)
        except (OSError, ValueError):
            jobs.finish(job_id, "failed", detail="Could not observe the approved verifier edit inputs.")
            return
    if row["terminal"]:
        from wairu.sessions.job_terminal import run_terminal

        task = asyncio.create_task(run_terminal(
            jobs, job_id, command, cwd=cwd, timeout_seconds=row["seconds"], output=output,
            on_process_sample=observe_process_sample,
        ))
    else:
        token = shell_output_sink.set(output)
        try:
            task = asyncio.create_task(run_local_command(
                command, cwd=cwd, timeout_seconds=row["seconds"], output_limit=0, termination_grace=0.5,
                on_started=arm_detach if 0 < detach_after < row["seconds"] else None,
                on_process_sample=observe_process_sample,
                shell_executable=shell_executable,
            ))
        finally:
            shell_output_sink.reset(token)
    try:
        while not task.done():
            await asyncio.wait((task,), timeout=0.1)
            output.flush()
            if not task.done() and await asyncio.to_thread(jobs.cancelled, job_id):
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                output.flush()
                jobs.finish(job_id, "cancelled", detail="The supervisor stopped the command.",
                            resource_usage=_waited_child_usage())
                return
            if not task.done() and started_at is not None and (elapsed := loop.time() - started_at) >= detach_after:
                if elapsed < row["seconds"]:
                    await asyncio.to_thread(jobs.detach_at_deadline, job_id)
                started_at = None
            if not task.done() and pending_process_sample is not None:
                sample, pending_process_sample = pending_process_sample, None
                await asyncio.to_thread(jobs.publish_process_sample, job_id, sample)
        result = task.result()
        usage = _waited_child_usage()
        if output.failed:
            jobs.finish(job_id, "failed", returncode=None if result["timed_out"] else result["returncode"],
                        detail="Output storage failed after the command started.", resource_usage=usage)
        else:
            edit_inputs = None
            if edit_plan is not None:
                edit_inputs = {"plan_sha256": contract_digest(edit_plan), "before": before_edits,
                               "after": await asyncio.to_thread(observe_verifier_edit_plan, cwd, edit_plan)}
            if result["timed_out"]:
                jobs.finish(job_id, "timed_out", detail=f"Command reached its {row['seconds']}-second timeout.",
                            resource_usage=usage, verifier_edit_inputs=edit_inputs)
            else:
                jobs.finish(job_id, "exited", returncode=result["returncode"], resource_usage=usage,
                            verifier_edit_inputs=edit_inputs)
    except (OSError, ValueError):
        jobs.finish(job_id, "failed", detail="The supervisor could not complete local execution.")
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def main():
    directory, job_id = sys.argv[1:]
    jobs = ProcessJobs.for_worker(Path(directory))
    with suppress(CoordinatorBusy), jobs.worker_lease(job_id):
        if row := jobs.begin(job_id):
            with jobs.output_connection() as connection:
                asyncio.run(supervise(jobs, job_id, row, connection))


if __name__ == "__main__":
    main()
